// SPDX-License-Identifier: MIT
//! Block splitting: an exact dynamic program (Viterbi) over block types
//! with a constant switch cost, plus helpers to convert between per-symbol
//! type labels and block splits.

use crate::checked;
use crate::types::Error;
use krapfli::ir::BlockSplit;

/// Largest number of decision bits the dynamic program may store.
const MAX_DECISION_BITS: usize = 1 << 31;

/// Chooses a block type for each of `n` symbols minimizing the sum of
/// per-symbol costs plus `switch` per change of type. `fill(i, row)` writes
/// the cost of symbol `i` under every type into `row`. `None` when the
/// decision table would be too large.
///
/// # Errors
/// [`Error::AllocationFailed`] if the decision table cannot be allocated.
pub(super) fn viterbi<F>(
    n: usize,
    num_types: usize,
    switch: f64,
    mut fill: F,
) -> Result<Option<Vec<u8>>, Error>
where
    F: FnMut(usize, &mut [f64]),
{
    if num_types == 0 || num_types > 256 || n == 0 {
        return Ok(None);
    }
    let words = checked::div_ceil(num_types, 64);
    let Some(cells) = n.checked_mul(words) else {
        return Ok(None);
    };
    if cells.saturating_mul(64) > MAX_DECISION_BITS {
        return Ok(None);
    }
    let mut switched = checked::filled(cells, 0u64)?;
    let mut best_prev: Vec<u8> = Vec::new();
    best_prev
        .try_reserve_exact(n)
        .map_err(|_| Error::AllocationFailed)?;
    let mut acc = checked::filled(num_types, 0.0f64)?;
    let mut row = checked::filled(num_types, 0.0f64)?;
    let (mut min_t, mut min) = (0usize, 0.0f64);
    for (i, bits) in checked::chunks_exact_mut(&mut switched, words).enumerate() {
        best_prev.push(u8::try_from(min_t).unwrap_or(0));
        fill(i, &mut row);
        let threshold = if i == 0 { f64::INFINITY } else { min + switch };
        (min_t, min) = step(&mut acc, &row, threshold, min, bits);
    }
    let mut t = min_t;
    let mut out = checked::filled(n, 0u8)?;
    for i in (0..n).rev() {
        if let Some(o) = out.get_mut(i) {
            *o = u8::try_from(t).unwrap_or(0);
        }
        let row = switched.get(i.saturating_mul(words)..).unwrap_or(&[]);
        if get_bit(row, t) {
            t = usize::from(best_prev.get(i).copied().unwrap_or(0));
        }
    }
    Ok(Some(out))
}

/// One dynamic programming step: every type either continues or switches
/// from the cheapest type (`threshold = min + switch`), then pays `row`.
/// Records switches in `bits`; returns the first cheapest type and its cost.
fn step(acc: &mut [f64], row: &[f64], threshold: f64, min: f64, bits: &mut [u64]) -> (usize, f64) {
    if acc.len() < 16 {
        return step_scalar(acc, row, threshold, min, bits);
    }
    let lanes = checked::chunks_mut(acc, 64)
        .zip(checked::chunks(row, 64))
        .zip(bits.iter_mut());
    for ((a64, r64), word) in lanes {
        let mut flags = [0u8; 64];
        for ((a, &r), f) in a64.iter_mut().zip(r64).zip(&mut flags) {
            let switch = *a > threshold;
            *f = u8::from(switch);
            let v = if switch { threshold } else { *a };
            *a = v - min + r;
        }
        *word = pack(&flags);
    }
    first_min(acc)
}

/// [`step`] for few types.
fn step_scalar(
    acc: &mut [f64],
    row: &[f64],
    threshold: f64,
    min: f64,
    bits: &mut [u64],
) -> (usize, f64) {
    let mut best = (0usize, f64::INFINITY);
    let mut mask = 0u64;
    for (t, (a, &r)) in acc.iter_mut().zip(row).enumerate() {
        let switch = *a > threshold;
        if switch {
            *a = threshold;
            mask |= 1u64.wrapping_shl(u32::try_from(t).unwrap_or(0));
        }
        *a = *a - min + r;
        if *a < best.1 {
            best = (t, *a);
        }
    }
    if let Some(w) = bits.first_mut() {
        *w = mask;
    }
    best
}

/// Bit `k` of the result is `flags[k]` (each 0 or 1).
fn pack(flags: &[u8; 64]) -> u64 {
    let (octets, _) = flags.as_chunks::<8>();
    let mut out = 0u64;
    for (k, o) in octets.iter().enumerate() {
        // Gathers the low bit of every byte into one byte.
        let byte = u64::from_le_bytes(*o).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        out |= byte.wrapping_shl(u32::try_from(k.saturating_mul(8)).unwrap_or(0));
    }
    out
}

/// The first index of the smallest value (by `<`) and that value;
/// `(0, INFINITY)` if no value is below infinity.
fn first_min(v: &[f64]) -> (usize, f64) {
    // Four interleaved lanes, each keeping its first minimum; the earliest
    // index among the lanes holding the overall minimum is the answer.
    let mut val = [f64::INFINITY; 4];
    let mut idx = [usize::MAX; 4];
    let (quads, rest) = v.as_chunks::<4>();
    for (q, quad) in quads.iter().enumerate() {
        let lanes = quad.iter().zip(&mut val).zip(&mut idx).enumerate();
        for (l, ((&x, v), i)) in lanes {
            if x < *v {
                *v = x;
                *i = q.saturating_mul(4).saturating_add(l);
            }
        }
    }
    let tail = v.len().saturating_sub(rest.len());
    let mut best = (usize::MAX, f64::INFINITY);
    for (k, &x) in rest.iter().enumerate() {
        if x < best.1 {
            best = (tail.saturating_add(k), x);
        }
    }
    for (&x, &i) in val.iter().zip(&idx) {
        if x < best.1 || (x <= best.1 && i < best.0) {
            best = (i, x);
        }
    }
    if best.0 == usize::MAX {
        (0, f64::INFINITY)
    } else {
        best
    }
}

fn get_bit(row: &[u64], t: usize) -> bool {
    row.get(t / 64)
        .is_some_and(|w| w.wrapping_shr(u32::try_from(t % 64).unwrap_or(0)) & 1 == 1)
}

/// Relabels types in first-occurrence order. Returns the number of types
/// used and `old -> new` (`None` for unused types), indexed by the old type.
pub(super) fn renumber(types: &mut [u8]) -> (usize, [Option<u8>; 256]) {
    let mut map = [None; 256];
    let mut next = 0u8;
    let mut used = 0usize;
    for t in types.iter_mut() {
        let Some(slot) = map.get_mut(usize::from(*t)) else {
            continue;
        };
        if let Some(v) = *slot {
            *t = v;
            continue;
        }
        *slot = Some(next);
        *t = next;
        next = next.saturating_add(1);
        used = used.saturating_add(1);
    }
    (used.max(1), map)
}

/// Runs of equal types as (type, length).
pub(super) fn runs(types: &[u8]) -> Vec<(u8, u32)> {
    let mut out: Vec<(u8, u32)> = Vec::new();
    for &t in types {
        match out.last_mut() {
            Some((last, len)) if *last == t => *len = len.saturating_add(1),
            _ => out.push((t, 1)),
        }
    }
    out
}

/// The block split of per-symbol `types` (already renumbered).
pub(super) fn to_split(types: &[u8], num_types: usize) -> BlockSplit {
    let r = runs(types);
    BlockSplit {
        num_types: u16::try_from(num_types.max(1)).unwrap_or(256),
        types: r.iter().map(|&(t, _)| t).collect(),
        lengths: r.iter().map(|&(_, l)| l).collect(),
    }
}

/// Per-symbol types of a block split covering `n` symbols.
pub(super) fn from_split(split: &BlockSplit, n: usize) -> Vec<u8> {
    let mut out = checked::with_capacity(n);
    for (&t, &len) in split.types.iter().zip(&split.lengths) {
        let len = usize::try_from(len).unwrap_or(0);
        out.extend(core::iter::repeat_n(t, len));
    }
    out.resize(n, out.last().copied().unwrap_or(0));
    out
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(clippy::arithmetic_side_effects, clippy::cast_precision_loss)]
mod tests {
    use super::*;

    #[test]
    fn dp_finds_blocks() {
        // Symbols 0..10 prefer type 0, 10..20 type 1.
        let cost = |i: usize, t: usize| if (i < 10) == (t == 0) { 0.0 } else { 3.0 };
        let fill = |i: usize, row: &mut [f64]| {
            for (t, r) in row.iter_mut().enumerate() {
                *r = cost(i, t);
            }
        };
        let out = viterbi(20, 2, 5.0, fill).unwrap().unwrap();
        assert_eq!(&out[..10], &[0; 10]);
        assert_eq!(&out[10..], &[1; 10]);
        // A switch costing more than the gain keeps one type.
        let out = viterbi(20, 2, 100.0, fill).unwrap().unwrap();
        assert!(out.iter().all(|&t| t == out[0]));
    }

    #[test]
    fn many_types() {
        let cost = |i: usize, t: usize| if t == (i / 5) % 70 { 0.0 } else { 9.0 };
        let fill = |i: usize, row: &mut [f64]| {
            for (t, r) in row.iter_mut().enumerate() {
                *r = cost(i, t);
            }
        };
        let out = viterbi(350, 70, 4.0, fill).unwrap().unwrap();
        for (i, &t) in out.iter().enumerate() {
            assert_eq!(usize::from(t), (i / 5) % 70);
        }
    }

    #[test]
    fn helpers() {
        let mut t = vec![2, 2, 0, 2, 1];
        let (n, map) = renumber(&mut t);
        assert_eq!((n, t.clone()), (3, vec![0, 0, 1, 0, 2]));
        assert_eq!(map[..4], [Some(1), Some(2), Some(0), None]);
        let s = to_split(&t, n);
        assert_eq!(s.lengths, vec![2, 1, 1, 1]);
        assert_eq!(from_split(&s, 5), t);
        assert_eq!(runs(&[]), vec![]);
    }

    #[test]
    fn first_min_takes_the_first_of_equal_minima() {
        assert_eq!(first_min(&[]), (0, f64::INFINITY));
        assert_eq!(first_min(&[f64::INFINITY; 5]), (0, f64::INFINITY));
        // Ties within a lane, across lanes, between the lanes and the tail,
        // and within the tail.
        assert_eq!(
            first_min(&[1.0, 5.0, 5.0, 5.0, 1.0, 5.0, 5.0, 5.0]),
            (0, 1.0)
        );
        assert_eq!(first_min(&[5.0, 1.0, 1.0, 5.0]), (1, 1.0));
        assert_eq!(first_min(&[1.0, 1.0, 5.0, 5.0]), (0, 1.0));
        assert_eq!(first_min(&[1.0, 5.0, 5.0, 5.0, 1.0]), (0, 1.0));
        assert_eq!(first_min(&[5.0, 5.0, 5.0, 5.0, 2.0, 2.0]), (4, 2.0));
        assert_eq!(first_min(&[5.0, 5.0, 3.0, 5.0, 2.0, 1.0, 1.0]), (5, 1.0));
    }

    #[test]
    fn dp_rejects_empty_and_oversized_type_counts() {
        let fill = |_: usize, row: &mut [f64]| row.fill(1.0);
        assert_eq!(viterbi(3, 0, 1.0, fill).unwrap(), None);
        assert_eq!(viterbi(0, 3, 1.0, fill).unwrap(), None);
        assert_eq!(viterbi(3, 257, 1.0, fill).unwrap(), None);
        assert_eq!(viterbi(3, 256, 1.0, fill).unwrap(), Some(vec![0; 3]));
    }

    #[test]
    fn dp_continues_a_type_on_a_tie_with_switching() {
        // Symbol 1 costs as much in type 1 continued from symbol 0 as when
        // switching from the cheaper type 0: the type is kept (one block).
        let fill = |i: usize, row: &mut [f64]| {
            row.fill(10.0);
            // Symbol 0: type 0 costs 0, type 1 costs 1. Symbol 1: type 1 costs 0.
            let cheap: &[(usize, f64)] = if i == 0 {
                &[(0, 0.0), (1, 1.0)]
            } else {
                &[(1, 0.0)]
            };
            for &(t, c) in cheap {
                row[t] = c;
            }
        };
        for num_types in [3, 16, 70] {
            let out = viterbi(2, num_types, 1.0, fill).unwrap().unwrap();
            assert_eq!(out, vec![1, 1], "{num_types} types");
        }
    }

    #[test]
    fn first_min_breaks_ties_across_lanes_by_index() {
        // Lane 0 holds the minimum at index 4, lane 1 at index 1.
        assert_eq!(
            first_min(&[5.0, 0.0, 5.0, 5.0, 0.0, 5.0, 5.0, 5.0]),
            (1, 0.0)
        );
        // A lane minimum equal to a tail value comes first.
        assert_eq!(first_min(&[5.0, 5.0, 2.0, 5.0, 2.0]), (2, 2.0));
        assert_eq!(first_min(&[f64::INFINITY; 6]), (0, f64::INFINITY));
    }

    #[test]
    fn viterbi_declines_a_table_too_large_before_allocating_it() {
        let fill = |_: usize, _: &mut [f64]| {};
        assert_eq!(viterbi(1 << 60, 1, 4.0, fill).unwrap(), None);
    }
}
