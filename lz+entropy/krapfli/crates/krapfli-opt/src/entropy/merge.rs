// SPDX-License-Identifier: MIT
//! Greedy agglomerative merging of histograms by estimated cost.
//!
//! Pairwise merge deltas are kept in a table together with the minimum of
//! every row, so finding the cheapest pair costs one pass over the rows and
//! a merge only rescans the rows whose minimum it invalidated. Ties resolve
//! to the first row and then the first column, as a full scan would.

use super::kernel::{estimate, estimate_sum, mask_of, or_into};
use crate::checked;
use crate::types::Error;
use core::cmp::Ordering;

/// A set of clusters being merged.
struct Pool {
    hists: Vec<Vec<u32>>,
    masks: Vec<Vec<u64>>,
    cost: Vec<f64>,
    alive: Vec<bool>,
    /// Cluster of every item.
    of_item: Vec<usize>,
}

/// How far greedy merging goes.
#[derive(Debug, Clone, Copy)]
pub(super) struct MergeRule {
    /// Merges are forced while there are more clusters than this.
    pub(super) max_clusters: usize,
    /// Continue past non-improving merges, scoring with the context map.
    pub(super) map_aware: bool,
}

/// Adds `src` into `dst`.
pub(super) fn add_into(dst: &mut [u32], src: &[u32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = d.saturating_add(s);
    }
}

impl Pool {
    fn new(hists: Vec<Vec<u32>>) -> Result<Self, Error> {
        let masks: Vec<Vec<u64>> = hists
            .iter()
            .map(|h| mask_of(h))
            .collect::<Result<_, Error>>()?;
        let cost = hists
            .iter()
            .zip(&masks)
            .map(|(h, m)| estimate(h, m))
            .collect();
        let n = hists.len();
        Ok(Self {
            hists,
            masks,
            cost,
            alive: checked::filled(n, true)?,
            of_item: (0..n).collect(),
        })
    }

    fn alive_count(&self) -> usize {
        self.alive.iter().filter(|&&a| a).count()
    }

    fn is_alive(&self, i: usize) -> bool {
        self.alive.get(i).copied().unwrap_or(false)
    }

    fn delta(&self, i: usize, j: usize) -> f64 {
        let parts = (
            self.hists.get(i),
            self.hists.get(j),
            self.masks.get(i),
            self.masks.get(j),
        );
        match parts {
            (Some(a), Some(b), Some(ma), Some(mb)) => {
                let base = self.cost.get(i).copied().unwrap_or(0.0)
                    + self.cost.get(j).copied().unwrap_or(0.0);
                estimate_sum(a, b, ma, mb) - base
            }
            _ => f64::INFINITY,
        }
    }

    /// Merges cluster `j` into `i`.
    fn merge(&mut self, i: usize, j: usize) {
        let taken = self.hists.get_mut(j).map_or_else(Vec::new, core::mem::take);
        let taken_mask = self.masks.get_mut(j).map_or_else(Vec::new, core::mem::take);
        if let (Some(h), Some(m)) = (self.hists.get_mut(i), self.masks.get_mut(i)) {
            add_into(h, &taken);
            or_into(m, &taken_mask);
            let c = estimate(h, m);
            if let Some(slot) = self.cost.get_mut(i) {
                *slot = c;
            }
        }
        if let Some(a) = self.alive.get_mut(j) {
            *a = false;
        }
        if let Some(c) = self.cost.get_mut(j) {
            *c = 0.0;
        }
        for c in &mut self.of_item {
            if *c == j {
                *c = i;
            }
        }
    }

    fn total(&self) -> f64 {
        checked::sum_f64(self.cost.iter().copied())
    }
}

/// Order of two (delta, column) entries: by delta, then by column.
fn entry_cmp(a: (f64, usize), b: (f64, usize)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
}

/// Pairwise merge deltas (upper triangle), kept up to date as clusters merge.
struct PairTable {
    n: usize,
    delta: Vec<f64>,
    /// Minimum (delta, column) of every row; column `n` for an empty row.
    row_min: Vec<(f64, usize)>,
}

impl PairTable {
    fn new(pool: &Pool) -> Result<Self, Error> {
        let n = pool.hists.len();
        let mut delta = checked::filled(n.saturating_mul(n), f64::INFINITY)?;
        for (i, row) in checked::chunks_exact_mut(&mut delta, n.max(1)).enumerate() {
            for (j, d) in row.iter_mut().enumerate().skip(i.saturating_add(1)) {
                *d = pool.delta(i, j);
            }
        }
        let mut table = Self {
            n,
            delta,
            row_min: checked::filled(n, (f64::INFINITY, n))?,
        };
        for i in 0..n {
            table.rescan(i);
        }
        Ok(table)
    }

    /// Recomputes the minimum of row `i`.
    fn rescan(&mut self, i: usize) {
        let start = i.saturating_mul(self.n);
        let row = self
            .delta
            .get(start..start.saturating_add(self.n))
            .unwrap_or(&[]);
        let mut best = (f64::INFINITY, self.n);
        for (j, &d) in row.iter().enumerate().skip(i.saturating_add(1)) {
            if best.1 == self.n || d.total_cmp(&best.0) == Ordering::Less {
                best = (d, j);
            }
        }
        if let Some(slot) = self.row_min.get_mut(i) {
            *slot = best;
        }
    }

    /// The cheapest live pair (dead clusters have infinite deltas).
    fn best(&self) -> Option<(usize, usize, f64)> {
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, &(d, j)) in self.row_min.iter().enumerate() {
            if j >= self.n || !d.is_finite() {
                continue;
            }
            if best.is_none_or(|b| d.total_cmp(&b.2) == Ordering::Less) {
                best = Some((i, j, d));
            }
        }
        best
    }

    /// Sets the delta of the pair `a < b` and keeps row `a`'s minimum.
    fn set(&mut self, a: usize, b: usize, d: f64) {
        if let Some(slot) = self
            .delta
            .get_mut(a.saturating_mul(self.n).saturating_add(b))
        {
            *slot = d;
        }
        let Some(&cur) = self.row_min.get(a) else {
            return;
        };
        if cur.1 >= self.n || entry_cmp((d, b), cur) == Ordering::Less {
            if let Some(slot) = self.row_min.get_mut(a) {
                *slot = (d, b);
            }
        } else if cur.1 == b {
            self.rescan(a);
        }
    }

    /// Recomputes the deltas of cluster `i` (infinite if `i` is dead).
    fn update(&mut self, pool: &Pool, i: usize) {
        let live_i = pool.is_alive(i);
        for j in 0..self.n {
            if j == i {
                continue;
            }
            let d = if live_i && pool.is_alive(j) {
                pool.delta(i, j)
            } else {
                f64::INFINITY
            };
            if j < i {
                self.set(j, i, d);
            } else if let Some(slot) = self
                .delta
                .get_mut(i.saturating_mul(self.n).saturating_add(j))
            {
                *slot = d;
            }
        }
        self.rescan(i);
    }
}

/// Greedy agglomerative merging of `hists` (one per item). Returns the
/// cluster of every item, numbered `0..k`.
///
/// `score` maps an item partition to a context map cost (never negative);
/// it is used only when `rule.map_aware` is set, and only when it can
/// matter (the tree costs alone must beat the best total so far).
pub(super) fn merge_greedy<F>(
    hists: Vec<Vec<u32>>,
    rule: MergeRule,
    score: F,
) -> Result<Vec<usize>, Error>
where
    F: Fn(&[usize]) -> Result<f64, Error>,
{
    let mut pool = Pool::new(hists)?;
    let mut table = PairTable::new(&pool)?;
    let mut best_total = f64::INFINITY;
    let mut best: Vec<usize> = pool.of_item.clone();
    loop {
        let forced = pool.alive_count() > rule.max_clusters;
        if !forced && let Some(total) = total_below(&pool, rule, &score, best_total)? {
            best_total = total;
            best.clone_from(&pool.of_item);
        }
        let Some((i, j, d)) = table.best() else {
            break;
        };
        if !forced && d >= 0.0 && !rule.map_aware {
            break;
        }
        pool.merge(i, j);
        table.update(&pool, i);
        table.update(&pool, j);
    }
    if best_total.is_infinite() {
        best.clone_from(&pool.of_item);
    }
    dense_labels(&best)
}

/// The total cost of the current partition (trees plus, if map-aware, the
/// context map score) if it is below `bound`. The score is not negative,
/// so it is not computed when the trees alone reach `bound`.
fn total_below<F>(pool: &Pool, rule: MergeRule, score: &F, bound: f64) -> Result<Option<f64>, Error>
where
    F: Fn(&[usize]) -> Result<f64, Error>,
{
    let trees = pool.total();
    if trees >= bound {
        return Ok(None);
    }
    let total = if rule.map_aware {
        trees + score(&pool.of_item)?
    } else {
        trees
    };
    Ok((total < bound).then_some(total))
}

/// Relabels cluster ids to `0..k` in first-occurrence order.
fn dense_labels(of_item: &[usize]) -> Result<Vec<usize>, Error> {
    let mut map: Vec<Option<usize>> = checked::filled(of_item.len(), None)?;
    let mut next = 0usize;
    Ok(of_item
        .iter()
        .map(|&c| match map.get_mut(c) {
            Some(Some(v)) => *v,
            Some(slot) => {
                let v = next;
                *slot = Some(v);
                next = next.saturating_add(1);
                v
            }
            None => 0,
        })
        .collect())
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!`"
)]
#[allow(clippy::arithmetic_side_effects, clippy::cast_precision_loss)]
mod tests {
    use super::*;

    /// A context map score that grows with the number of clusters.
    #[expect(
        clippy::unnecessary_wraps,
        reason = "`merge_greedy` takes a fallible score"
    )]
    fn score(of_item: &[usize]) -> Result<f64, Error> {
        let mut seen = vec![false; of_item.len()];
        for &c in of_item {
            seen[c] = true;
        }
        Ok(super::super::cost::f64_of_usize(seen.iter().filter(|&&s| s).count()) * 7.5)
    }

    /// The live pair of least delta, the first in row-major order on a tie.
    fn cheapest_live_pair(pool: &Pool) -> Option<(usize, usize, f64)> {
        let n = pool.hists.len();
        let pairs = (0..n).filter(|&i| pool.is_alive(i)).flat_map(|i| {
            (i + 1..n)
                .filter(|&j| pool.is_alive(j))
                .map(move |j| (i, j))
        });
        let mut pick: Option<(usize, usize, f64)> = None;
        for (i, j) in pairs {
            let d = pool.delta(i, j);
            if pick.is_none_or(|p| d.total_cmp(&p.2) == Ordering::Less) {
                pick = Some((i, j, d));
            }
        }
        pick
    }

    /// A random histogram: about half its counts are zero.
    fn random_hist(next: &mut impl FnMut(u64) -> u64, alphabet: u64, scale: u64) -> Vec<u32> {
        (0..alphabet)
            .map(|_| {
                let c = next(40);
                if c < 20 {
                    0
                } else {
                    u32::try_from(c * next(scale)).unwrap()
                }
            })
            .collect()
    }

    /// [`merge_greedy`] with the cheapest pair found by a full scan of every
    /// live pair (first row, then first column, on a tie).
    fn reference(hists: Vec<Vec<u32>>, rule: MergeRule) -> Vec<usize> {
        let mut pool = Pool::new(hists).unwrap();
        let mut best_total = f64::INFINITY;
        let mut best = pool.of_item.clone();
        loop {
            let forced = pool.alive_count() > rule.max_clusters;
            if !forced && let Some(t) = total_below(&pool, rule, &score, best_total).unwrap() {
                best_total = t;
                best.clone_from(&pool.of_item);
            }
            let Some((i, j, d)) = cheapest_live_pair(&pool) else {
                break;
            };
            if !forced && d >= 0.0 && !rule.map_aware {
                break;
            }
            pool.merge(i, j);
        }
        if best_total.is_infinite() {
            best.clone_from(&pool.of_item);
        }
        dense_labels(&best).unwrap()
    }

    #[test]
    fn pair_table_matches_a_full_scan() {
        let mut seed = 7u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % m
        };
        for round in 0..1200 {
            let n = 2 + usize::try_from(next(40)).unwrap();
            let alphabet = 4 + next(12);
            let scale = [1, 3, 9, 50][round % 4 / 2 + usize::try_from(next(3)).unwrap() % 2];
            let hists: Vec<Vec<u32>> = (0..n)
                .map(|_| random_hist(&mut next, alphabet, scale))
                .collect();
            let max_clusters = [1, 2, 3, n][round % 4];
            for map_aware in [false, true] {
                let rule = MergeRule {
                    max_clusters,
                    map_aware,
                };
                assert_eq!(
                    merge_greedy(hists.clone(), rule, score).unwrap(),
                    reference(hists.clone(), rule),
                    "round {round}, rule {rule:?}"
                );
            }
        }
    }

    #[test]
    fn merging_stops_at_the_cluster_limit_when_nothing_pays() {
        // Single-symbol histograms of different symbols never pay to merge.
        let single = |k: usize| {
            let mut h = vec![0u32; 6];
            h[k] = 500;
            h
        };
        let hists: Vec<Vec<u32>> = (0..6).map(single).collect();
        let rule = |max_clusters| MergeRule {
            max_clusters,
            map_aware: false,
        };
        let count = |labels: Vec<usize>| labels.iter().max().map_or(0, |&m| m + 1);
        assert_eq!(
            count(merge_greedy(hists.clone(), rule(6), score).unwrap()),
            6
        );
        assert_eq!(
            count(merge_greedy(hists.clone(), rule(4), score).unwrap()),
            4
        );
        // Equal histograms always pay.
        let same = vec![vec![3, 1, 0, 0, 0, 0]; 4];
        assert_eq!(count(merge_greedy(same, rule(4), score).unwrap()), 1);
    }

    #[test]
    fn a_worsened_row_minimum_is_searched_again() {
        let mut table = PairTable {
            n: 4,
            delta: vec![f64::INFINITY; 16],
            row_min: vec![(f64::INFINITY, 4); 4],
        };
        table.set(0, 1, -5.0);
        table.set(0, 2, -3.0);
        table.set(0, 3, -1.0);
        assert_eq!(table.best(), Some((0, 1, -5.0)));
        // The cheapest pair got worse: the next cheapest takes its place.
        table.set(0, 1, 10.0);
        assert_eq!(table.best(), Some((0, 2, -3.0)));
    }
}
