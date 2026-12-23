// SPDX-License-Identifier: MIT
//! Optimal length-limited prefix codes by the package-merge algorithm
//! (Larmore and Hirschberg, 1990).

use crate::checked;
use crate::ir::PrefixCode;

/// Builds an optimal prefix code for `histogram` with code lengths at most `max_len`.
///
/// - No used symbol: `Single(0)` (any one-symbol code is equally valid).
/// - One used symbol: `Single(symbol)`.
/// - Otherwise: `Lengths` satisfying Kraft equality with every used symbol
///   coded, minimizing `sum(histogram[i] * len[i])`.
///
/// Returns `None` if `2^max_len` is smaller than the number of used symbols,
/// if `max_len > 15`, or if the alphabet exceeds `u16` indexing.
#[must_use]
pub fn optimal_code(histogram: &[u32], max_len: u8) -> Option<PrefixCode> {
    if max_len > 15 || histogram.len() > usize::from(u16::MAX) {
        return None;
    }
    let used = histogram.iter().filter(|&&c| c != 0).count();
    let mut leaves: Vec<(u64, u16)> = checked::with_capacity(used);
    for (sym, &count) in histogram.iter().enumerate() {
        if count != 0 {
            leaves.push((u64::from(count), u16::try_from(sym).ok()?));
        }
    }
    match leaves.as_slice() {
        [] => return Some(PrefixCode::Single(0)),
        [(_, s)] => return Some(PrefixCode::Single(*s)),
        _ => {}
    }
    if leaves.len() > 1usize.checked_shl(u32::from(max_len))? {
        return None;
    }
    leaves.sort_unstable();
    let counts = package_merge(&leaves, max_len)?;
    let mut lengths = checked::filled(histogram.len(), 0u8)?;
    for (&(_, sym), &len) in leaves.iter().zip(counts.iter()) {
        *lengths.get_mut(usize::from(sym))? = len;
    }
    Some(PrefixCode::Lengths(lengths))
}

/// Runs package-merge over sorted leaves; returns the code length of each leaf.
///
/// The lists are kept as weights only. Leaves and packages enter every merged
/// list in their own order, so the first `t` items of a list are the first `c`
/// leaves (each one level deeper) and the first `t - c` packages, which are the
/// first `2 * (t - c)` items of the list below. Walking the levels down from
/// the final selection of `2n - 2` items therefore gives every leaf's depth
/// without building the package forest.
fn package_merge(leaves: &[(u64, u16)], max_len: u8) -> Option<Vec<u8>> {
    let leaf_w: Vec<u64> = leaves.iter().map(|&(w, _)| w).collect();
    let levels = usize::from(max_len.saturating_sub(1));
    let width = leaves.len().checked_mul(2)?;
    // `is_leaf[k * width..]` flags the items of the merged list of level `k + 2`.
    let mut is_leaf: Vec<bool> = checked::with_capacity(levels.checked_mul(width)?);
    let mut lens: Vec<usize> = checked::with_capacity(levels);
    let mut list = leaf_w.clone();
    let mut packages: Vec<u64> = checked::with_capacity(leaves.len());
    let mut next: Vec<u64> = checked::with_capacity(width);
    // Levels left when the merged list stopped changing: each level is a
    // function of the list below it, so every later level repeats the last.
    let mut repeats = 0usize;
    for level in 0..levels {
        packages.clear();
        for &[a, b] in list.as_chunks::<2>().0 {
            packages.push(a.checked_add(b)?);
        }
        next.clear();
        merge_weights(&leaf_w, &packages, &mut next, &mut is_leaf);
        lens.push(next.len());
        core::mem::swap(&mut list, &mut next);
        if level > 0 && list == next {
            repeats = levels.checked_sub(level)?.checked_sub(1)?;
            break;
        }
    }
    let take = leaves.len().checked_mul(2)?.checked_sub(2)?;
    if take > list.len() {
        return None;
    }
    walk_levels(&is_leaf, &lens, repeats, take, leaves.len())
}

/// The depth of every leaf from the merged lists' leaf flags (`lens` gives
/// each level's length, and the last level repeats `repeats` more times
/// above the stored ones), starting from a selection of `take` items.
fn walk_levels(
    is_leaf: &[bool],
    lens: &[usize],
    repeats: usize,
    mut take: usize,
    n: usize,
) -> Option<Vec<u8>> {
    let mut depth = checked::filled(n, 0u8)?;
    let top = lens.last().copied().unwrap_or(0);
    let top_level = is_leaf.get(is_leaf.len().checked_sub(top)?..)?;
    for _ in 0..repeats {
        let c = top_level.get(..take)?.iter().filter(|&&x| x).count();
        deepen(depth.get_mut(..c)?)?;
        take = take.checked_sub(c)?.checked_mul(2)?;
    }
    let mut end = is_leaf.len();
    for &len in lens.iter().rev() {
        let level = is_leaf.get(end.checked_sub(len)?..end)?;
        end = end.checked_sub(len)?;
        let c = level.get(..take)?.iter().filter(|&&x| x).count();
        deepen(depth.get_mut(..c)?)?;
        take = take.checked_sub(c)?.checked_mul(2)?;
    }
    deepen(depth.get_mut(..take)?)?;
    Some(depth)
}

/// Adds one to every depth.
fn deepen(depth: &mut [u8]) -> Option<()> {
    for d in depth {
        *d = d.checked_add(1)?;
    }
    Some(())
}

/// Merges leaf and package weights into `out`, leaves first on ties, and
/// appends to `is_leaf` which items are leaves.
fn merge_weights(leaves: &[u64], packages: &[u64], out: &mut Vec<u64>, is_leaf: &mut Vec<bool>) {
    let (mut i, mut j) = (0usize, 0usize);
    loop {
        match (leaves.get(i), packages.get(j)) {
            (Some(&a), Some(&b)) => {
                if a <= b {
                    out.push(a);
                    is_leaf.push(true);
                    i = i.saturating_add(1);
                } else {
                    out.push(b);
                    is_leaf.push(false);
                    j = j.saturating_add(1);
                }
            }
            (Some(&a), None) => {
                out.push(a);
                is_leaf.push(true);
                i = i.saturating_add(1);
            }
            (None, Some(&b)) => {
                out.push(b);
                is_leaf.push(false);
                j = j.saturating_add(1);
            }
            (None, None) => return,
        }
    }
}

/// Total bits to code `histogram` with `code`, or `None` if a used symbol is not coded.
#[must_use]
pub(crate) fn data_cost(histogram: &[u32], code: &PrefixCode) -> Option<u64> {
    let mut total = 0u64;
    for (sym, &count) in histogram.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let len = super::symbol_cost(code, sym)?;
        total = total.saturating_add(u64::from(count).saturating_mul(u64::from(len)));
    }
    Some(total)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;
    use crate::prefix::kraft_sum;

    fn lengths(code: &PrefixCode) -> Vec<u8> {
        match code {
            PrefixCode::Lengths(l) => l.clone(),
            PrefixCode::Single(_) => Vec::new(),
        }
    }

    #[test]
    fn trivial_cases() {
        assert_eq!(optimal_code(&[0, 0], 15), Some(PrefixCode::Single(0)));
        assert_eq!(optimal_code(&[0, 5, 0], 15), Some(PrefixCode::Single(1)));
        assert_eq!(
            lengths(&optimal_code(&[3, 0, 9], 15).unwrap()),
            vec![1, 0, 1]
        );
        assert_eq!(optimal_code(&[1, 1, 1], 1), None);
        assert_eq!(optimal_code(&[1, 1], 16), None);
    }

    #[test]
    fn matches_huffman_when_unconstrained() {
        let hist = [45, 13, 12, 16, 9, 5];
        let l = lengths(&optimal_code(&hist, 15).unwrap());
        let cost: u64 = hist
            .iter()
            .zip(&l)
            .map(|(&h, &l)| u64::from(h) * u64::from(l))
            .sum();
        assert_eq!(cost, 224);
        assert_eq!(kraft_sum(&l), Some(1 << 15));
    }

    #[test]
    fn respects_limit() {
        let hist: Vec<u32> = (0..20).map(|i| 1u32 << i).collect();
        for max in 5..=15u8 {
            let l = lengths(&optimal_code(&hist, max).unwrap());
            assert!(l.iter().all(|&x| x >= 1 && x <= max));
            assert_eq!(kraft_sum(&l), Some(1 << 15));
        }
    }

    /// Merges leaf and package ids by weight, leaves first on ties.
    fn merge_ids(
        arena: &[(u64, Option<(usize, usize)>)],
        leaves: &[usize],
        packages: &[usize],
    ) -> Vec<usize> {
        let (mut i, mut j, mut out) = (0, 0, Vec::new());
        while i < leaves.len() || j < packages.len() {
            let leaf_first = j == packages.len()
                || (i < leaves.len() && arena[leaves[i]].0 <= arena[packages[j]].0);
            if leaf_first {
                out.push(leaves[i]);
                i += 1;
            } else {
                out.push(packages[j]);
                j += 1;
            }
        }
        out
    }

    /// The package-merge forest the fast version replaces: the reference.
    fn forest_depths(leaves: &[(u64, u16)], max_len: u8) -> Option<Vec<u8>> {
        // (weight, children or None for a leaf)
        let mut arena: Vec<(u64, Option<(usize, usize)>)> =
            leaves.iter().map(|&(w, _)| (w, None)).collect();
        let leaf_ids: Vec<usize> = (0..leaves.len()).collect();
        let mut list = leaf_ids.clone();
        for _ in 1..max_len {
            let mut packages = Vec::new();
            for pair in list.as_chunks::<2>().0 {
                arena.push((
                    arena[pair[0]].0 + arena[pair[1]].0,
                    Some((pair[0], pair[1])),
                ));
                packages.push(arena.len() - 1);
            }
            list = merge_ids(&arena, &leaf_ids, &packages);
        }
        let mut depth = vec![0u8; leaves.len()];
        let mut stack = list.get(..leaves.len() * 2 - 2)?.to_vec();
        while let Some(id) = stack.pop() {
            match arena[id].1 {
                None => depth[id] += 1,
                Some((a, b)) => stack.extend([a, b]),
            }
        }
        Some(depth)
    }

    #[test]
    fn matches_package_merge_forest() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..400 {
            let n = 2 + (next() % 300) as usize;
            let spread = 1 + (next() % 20);
            let mut leaves: Vec<(u64, u16)> = (0..n)
                .map(|s| (1 + (next() % (1 << spread)) * ((next() % 3) + 1), s as u16))
                .collect();
            leaves.sort_unstable();
            for max_len in [1u8, 2, 5, 7, 9, 11, 15]
                .into_iter()
                .filter(|&m| n <= 1 << m)
            {
                assert_eq!(
                    package_merge(&leaves, max_len),
                    forest_depths(&leaves, max_len),
                    "round {round} n {n} max {max_len}"
                );
            }
        }
    }

    #[test]
    fn data_cost_counts() {
        let code = PrefixCode::Lengths(vec![1, 2, 2]);
        assert_eq!(data_cost(&[3, 1, 0], &code), Some(5));
        assert_eq!(data_cost(&[0, 0, 1, 1], &code), None);
        assert_eq!(data_cost(&[4], &PrefixCode::Single(0)), Some(0));
    }

    #[test]
    fn alphabet_size_limit() {
        let hist = |n: usize| {
            let mut h = vec![0u32; n];
            h[0] = 3;
            h[n - 1] = 5;
            h
        };
        assert!(optimal_code(&hist(usize::from(u16::MAX)), 15).is_some());
        assert_eq!(optimal_code(&hist(usize::from(u16::MAX) + 1), 15), None);
        assert_eq!(optimal_code(&hist(usize::from(u16::MAX) + 2), 15), None);
    }

    #[test]
    fn leaf_count_limit_is_two_to_the_max_len() {
        // Exactly 2^max_len symbols fit as a flat code; one more does not.
        let flat = optimal_code(&[7, 3, 9, 1], 2).unwrap();
        assert_eq!(lengths(&flat), vec![2, 2, 2, 2]);
        assert_eq!(optimal_code(&[7, 3, 9, 1, 4], 2), None);
        let flat = optimal_code(&[1; 8], 3).unwrap();
        assert_eq!(lengths(&flat), vec![3; 8]);
        assert_eq!(optimal_code(&[1; 9], 3), None);
        assert_eq!(optimal_code(&[1; 9], 4).map(|c| lengths(&c).len()), Some(9));
    }
}
