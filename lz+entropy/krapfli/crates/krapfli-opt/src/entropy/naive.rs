// SPDX-License-Identifier: MIT
//! A literal context map candidate clustered from scratch by Shannon cost
//! alone.
//!
//! The main clustering ([`super::cluster`]) estimates tree headers while it
//! merges and stops where merges stop paying. On some files a plain
//! agglomerative clustering of the (block type, context) histograms down to
//! a fixed tree count, merging the pair whose union adds the fewest bits of
//! `n * H`, then refined by a few Lloyd passes, lands in a better local
//! optimum: on `vega-flights-5k.json` at effort 10 it gained 0.18% at the
//! same tree count and 0.47% at twice as many trees. The maps built here
//! are only candidates: the caller keeps one only on an exact-bit gain.

use super::cluster::{Units, compact, fill_empty};
use super::cost::{entropy_bits, f64_of};
use super::merge::add_into;
use crate::checked;
use crate::types::Error;

/// Most non-empty units clustered (above this the candidate is skipped:
/// the pair search is quadratic in the unit count).
const MAX_UNITS: usize = 512;

/// Lloyd passes after the merging.
const LLOYD_PASSES: usize = 4;

/// The context maps (one per tree count of `trees`, in order, without
/// duplicates) clustered from scratch from the unit histograms `units`.
/// Empty when there are more than [`MAX_UNITS`] non-empty units.
pub(super) fn maps(units: &Units, trees: &[usize]) -> Result<Vec<Vec<u8>>, Error> {
    let used: Vec<usize> = (0..units.len())
        .filter(|&u| units.row(u).iter().any(|&c| c > 0))
        .collect();
    let mut out: Vec<Vec<u8>> = Vec::new();
    if used.len() > MAX_UNITS || used.is_empty() {
        return Ok(out);
    }
    for &k in trees {
        let k = k.clamp(1, 256).min(used.len());
        let groups = agglomerate(units, &used, k)?;
        let mut assign = assignment(&groups, units.len())?;
        lloyd(units, &used, &mut assign, groups.len())?;
        fill_empty(units, &mut assign);
        compact(&mut assign);
        if !out.contains(&assign) {
            out.push(assign);
        }
    }
    Ok(out)
}

/// The tree of every unit (0 for units in no group) given the units of
/// each tree.
fn assignment(groups: &[Vec<usize>], units: usize) -> Result<Vec<u8>, Error> {
    let mut assign = checked::filled(units, 0u8)?;
    for (c, members) in groups.iter().enumerate() {
        let tree = u8::try_from(c).unwrap_or(u8::MAX);
        for &u in members {
            if let Some(a) = assign.get_mut(u) {
                *a = tree;
            }
        }
    }
    Ok(assign)
}

/// A cluster being merged: its histogram, Shannon cost, and units.
struct Cluster {
    hist: Vec<u32>,
    cost: f64,
    members: Vec<usize>,
}

/// Bits added by coding `a` and `b` with one tree instead of two.
fn delta(a: &Cluster, b: &Cluster) -> f64 {
    let mut both = a.hist.clone();
    add_into(&mut both, &b.hist);
    entropy_bits(&both) - a.cost - b.cost
}

/// Greedy agglomerative merging of the units `used` down to `k` clusters
/// (the cheapest pair first; ties go to the first pair in scan order).
fn agglomerate(units: &Units, used: &[usize], k: usize) -> Result<Vec<Vec<usize>>, Error> {
    let mut clusters: Vec<Option<Cluster>> = used
        .iter()
        .map(|&u| {
            let hist = units.row(u).to_vec();
            let cost = entropy_bits(&hist);
            Some(Cluster {
                hist,
                cost,
                members: Vec::from([u]),
            })
        })
        .collect();
    let n = clusters.len();
    let mut pairs = checked::filled(n.saturating_mul(n), f64::INFINITY)?;
    for i in 0..n {
        update_row(&clusters, &mut pairs, i);
    }
    let mut alive = n;
    while alive > k {
        let Some((i, j)) = cheapest(&pairs, n) else {
            break;
        };
        let Some(taken) = clusters.get_mut(j).and_then(Option::take) else {
            break;
        };
        if let Some(Some(c)) = clusters.get_mut(i) {
            add_into(&mut c.hist, &taken.hist);
            c.cost = entropy_bits(&c.hist);
            c.members.extend(taken.members);
        }
        for x in 0..n {
            set(&mut pairs, n, x, j, f64::INFINITY);
        }
        update_row(&clusters, &mut pairs, i);
        alive = alive.saturating_sub(1);
    }
    Ok(clusters.into_iter().flatten().map(|c| c.members).collect())
}

/// Sets the delta of the unordered pair `(a, b)`.
fn set(pairs: &mut [f64], n: usize, a: usize, b: usize, d: f64) {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if let Some(slot) = pairs.get_mut(lo.saturating_mul(n).saturating_add(hi)) {
        *slot = d;
    }
}

/// Recomputes the deltas between cluster `i` and every other live cluster.
fn update_row(clusters: &[Option<Cluster>], pairs: &mut [f64], i: usize) {
    let n = clusters.len();
    let Some(Some(ci)) = clusters.get(i) else {
        return;
    };
    for (j, other) in clusters.iter().enumerate() {
        if let Some(cj) = other
            && j != i
        {
            set(pairs, n, i, j, delta(ci, cj));
        }
    }
}

/// The pair `(i, j)` with `i < j` of least finite delta.
fn cheapest(pairs: &[f64], n: usize) -> Option<(usize, usize)> {
    let mut best: Option<(f64, usize, usize)> = None;
    for (i, row) in checked::chunks_exact(pairs, n.max(1)).enumerate() {
        for (j, &d) in row.iter().enumerate().skip(i.saturating_add(1)) {
            if d.is_finite() && best.is_none_or(|b| d < b.0) {
                best = Some((d, i, j));
            }
        }
    }
    best.map(|(_, i, j)| (i, j))
}

/// Lloyd passes: every unit of `used` moves to the tree whose model (with
/// add-half smoothing, so unseen symbols have a finite cost) codes it
/// cheapest, until nothing moves.
fn lloyd(units: &Units, used: &[usize], assign: &mut [u8], trees: usize) -> Result<(), Error> {
    let a = units.alphabet.max(1);
    for _ in 0..LLOYD_PASSES {
        let mut sums = checked::filled(trees.saturating_mul(a), 0u32)?;
        for &u in used {
            let t = usize::from(assign.get(u).copied().unwrap_or(0));
            if let Some(dst) = checked::chunks_exact_mut(&mut sums, a).nth(t) {
                add_into(dst, units.row(u));
            }
        }
        let models = smoothed_models(&sums, a)?;
        let mut moved = false;
        for &u in used {
            let new = cheapest_tree(units.row(u), &models, a);
            if let Some(slot) = assign.get_mut(u)
                && *slot != new
            {
                *slot = new;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    Ok(())
}

/// The tree whose model (rows of `a` in `models`) codes `row` cheapest
/// (the first on a tie).
fn cheapest_tree(row: &[u32], models: &[f64], a: usize) -> u8 {
    let mut best = (f64::INFINITY, 0usize);
    for (t, model) in checked::chunks_exact(models, a).enumerate() {
        let bits = checked::sum_f64(row.iter().zip(model).map(|(&c, &m)| f64::from(c) * m));
        if bits < best.0 {
            best = (bits, t);
        }
    }
    u8::try_from(best.1).unwrap_or(u8::MAX)
}

/// `-log2 p` tables of every tree histogram of `sums` (rows of `a`), with
/// half a count added to every symbol.
fn smoothed_models(sums: &[u32], a: usize) -> Result<Vec<f64>, Error> {
    let mut models = checked::filled(sums.len(), 0.0f64)?;
    let half = f64_of(u64::try_from(a).unwrap_or(u64::MAX)) * 0.5;
    for (h, m) in checked::chunks_exact(sums, a).zip(checked::chunks_exact_mut(&mut models, a)) {
        let total = checked::sum_f64(h.iter().map(|&c| f64::from(c))) + half;
        for (&c, out) in h.iter().zip(m.iter_mut()) {
            *out = (total / (f64::from(c) + 0.5)).log2();
        }
    }
    Ok(models)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!`"
)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    fn units(rows: &[[u32; 4]]) -> Units {
        Units {
            counts: rows.iter().flatten().copied().collect(),
            alphabet: 4,
        }
    }

    #[test]
    fn similar_units_share_a_tree() {
        // Units 0 and 2 code symbol 0, units 1 and 3 symbol 3; unit 4 is empty.
        let u = units(&[
            [9, 1, 0, 0],
            [0, 0, 1, 9],
            [8, 2, 0, 0],
            [0, 1, 0, 8],
            [0, 0, 0, 0],
        ]);
        let out = maps(&u, &[2, 1, 2, 9]).unwrap();
        // The duplicate request for 2 trees is dropped; 9 is capped at 4 units.
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], vec![0, 1, 0, 1, 1]);
        assert_eq!(out[1], vec![0; 5]);
        assert_eq!(out[2], vec![0, 1, 2, 3, 3]);
    }

    #[test]
    fn too_many_units_give_no_candidate() {
        let rows: Vec<[u32; 4]> = (0..=MAX_UNITS).map(|_| [1, 0, 0, 0]).collect();
        assert_eq!(maps(&units(&rows), &[1]).unwrap(), Vec::<Vec<u8>>::new());
        assert_eq!(
            maps(&units(&[[0; 4]]), &[1]).unwrap(),
            Vec::<Vec<u8>>::new()
        );
    }

    #[test]
    fn exactly_the_unit_limit_is_clustered() {
        let rows: Vec<[u32; 4]> = (0..MAX_UNITS).map(|_| [1, 0, 0, 0]).collect();
        assert_eq!(maps(&units(&rows), &[1]).unwrap(), vec![vec![0; MAX_UNITS]]);
    }

    #[test]
    fn equal_models_go_to_the_first_tree() {
        let model = [1.0, 2.0, 3.0];
        let models: Vec<f64> = model.iter().chain(&model).chain(&model).copied().collect();
        assert_eq!(cheapest_tree(&[4, 1, 0], &models, 3), 0);
        let cheaper_last: Vec<f64> = model
            .iter()
            .chain(&model)
            .chain(&[0.5, 2.0, 3.0])
            .copied()
            .collect();
        assert_eq!(cheapest_tree(&[4, 1, 0], &cheaper_last, 3), 2);
    }

    /// [`lloyd`] written out: up to [`LLOYD_PASSES`] passes, stopping after
    /// a pass that moves nothing.
    fn lloyd_reference(units: &Units, used: &[usize], assign: &mut [u8], trees: usize) {
        let a = units.alphabet;
        for _ in 0..LLOYD_PASSES {
            let mut sums = vec![0u32; trees * a];
            for &u in used {
                let t = usize::from(assign[u]);
                add_into(&mut sums[t * a..(t + 1) * a], units.row(u));
            }
            let models = smoothed_models(&sums, a).unwrap();
            let before = assign.to_vec();
            for &u in used {
                assign[u] = cheapest_tree(units.row(u), &models, a);
            }
            if before == assign {
                break;
            }
        }
    }

    /// The assignment after one Lloyd pass from `start`.
    fn one_pass(u: &Units, start: &[u8], trees: usize) -> Vec<u8> {
        let mut sums = vec![0u32; trees * 4];
        for (i, &t) in start.iter().enumerate() {
            let t = usize::from(t);
            add_into(&mut sums[t * 4..t * 4 + 4], u.row(i));
        }
        let models = smoothed_models(&sums, 4).unwrap();
        (0..start.len())
            .map(|i| cheapest_tree(u.row(i), &models, 4))
            .collect()
    }

    #[test]
    fn lloyd_runs_until_nothing_moves() {
        let mut seed = 11u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            usize::try_from((seed >> 33) % m).unwrap()
        };
        let mut multi_pass = 0;
        for _ in 0..200 {
            let n = 4 + next(12);
            let rows: Vec<[u32; 4]> = (0..n)
                .map(|_| core::array::from_fn(|_| u32::try_from(next(30)).unwrap()))
                .collect();
            let u = units(&rows);
            let used: Vec<usize> = (0..n).collect();
            let trees = 2 + next(3);
            let start: Vec<u8> = (0..n)
                .map(|_| u8::try_from(next(u64::try_from(trees).unwrap())).unwrap())
                .collect();
            let mut want = start.clone();
            lloyd_reference(&u, &used, &mut want, trees);
            let mut got = start.clone();
            lloyd(&u, &used, &mut got, trees).unwrap();
            assert_eq!(got, want);
            // Count the cases where a second pass still moved something.
            if one_pass(&u, &start, trees) != got {
                multi_pass += 1;
            }
        }
        assert!(multi_pass > 10, "{multi_pass}");
    }
}
