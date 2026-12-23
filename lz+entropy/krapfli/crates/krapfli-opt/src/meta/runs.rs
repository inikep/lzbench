// SPDX-License-Identifier: MIT
//! Block split surgery for meta-block restructuring.
//!
//! A [`Runs`] is a block split whose type labels are wide (`u16`), so that the
//! splits of two meta-blocks can be concatenated without running out of
//! labels. [`finish_split`] turns it back into a valid [`BlockSplit`]: types
//! renumbered in order of first appearance (so the first block has type 0),
//! unused types dropped, adjacent blocks of equal type joined, and labels
//! beyond the 256 allowed folded onto the last one.

use crate::checked;
use krapfli::ir::BlockSplit;

/// Largest number of block types or prefix trees of one category.
const MAX_TYPES: usize = 256;

/// A block split with wide type labels.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct Runs {
    /// Type label of each block.
    pub(super) types: Vec<u16>,
    /// Number of symbols in each block (each at least 1).
    pub(super) lengths: Vec<u32>,
}

impl Runs {
    /// The runs of `split`.
    pub(super) fn of(split: &BlockSplit) -> Self {
        Self {
            types: split.types.iter().map(|&t| u16::from(t)).collect(),
            lengths: split.lengths.clone(),
        }
    }

    /// Adds `by` to every type label (saturating).
    pub(super) fn offset(&mut self, by: u16) {
        for t in &mut self.types {
            *t = t.saturating_add(by);
        }
    }

    /// Appends the blocks of `other`.
    pub(super) fn append(&mut self, other: &Self) {
        self.types.extend_from_slice(&other.types);
        self.lengths.extend_from_slice(&other.lengths);
    }

    /// Total number of symbols covered.
    #[cfg(test)]
    pub(super) fn total(&self) -> u64 {
        crate::checked::sum_u64_saturating(self.lengths.iter().map(|&l| u64::from(l)))
    }

    /// Removes the last symbol (and its block if it becomes empty).
    pub(super) fn trim_last(&mut self) {
        if let Some(len) = self.lengths.last_mut() {
            *len = len.saturating_sub(1);
            if *len == 0 {
                self.lengths.pop();
                self.types.pop();
            }
        }
    }

    /// Adds one symbol at the front, in the first block (or in a new block
    /// of type `fallback` when there are no blocks).
    pub(super) fn grow_front(&mut self, fallback: u16) {
        if let Some(len) = self.lengths.first_mut() {
            *len = len.saturating_add(1);
        } else {
            self.types.push(fallback);
            self.lengths.push(1);
        }
    }

    /// Splits into the first `at` symbols and the rest.
    pub(super) fn cut(&self, at: u64) -> (Self, Self) {
        let mut left = Self::default();
        let mut right = Self::default();
        let mut seen = 0u64;
        for (&t, &len) in self.types.iter().zip(&self.lengths) {
            let end = seen.saturating_add(u64::from(len));
            if end <= at {
                left.types.push(t);
                left.lengths.push(len);
            } else if seen >= at {
                right.types.push(t);
                right.lengths.push(len);
            } else {
                let head = u32::try_from(at.saturating_sub(seen)).unwrap_or(len);
                left.types.push(t);
                left.lengths.push(head);
                right.types.push(t);
                right.lengths.push(len.saturating_sub(head));
            }
            seen = end;
        }
        (left, right)
    }
}

/// Turns `runs` into a valid split. Returns the split and, for every new
/// type, the wide label it came from.
pub(super) fn finish_split(runs: &Runs) -> (BlockSplit, Vec<u16>) {
    let mut old_of_new: Vec<u16> = Vec::new();
    let mut types: Vec<u8> = Vec::new();
    let mut lengths: Vec<u32> = Vec::new();
    for (&old, &len) in runs.types.iter().zip(&runs.lengths) {
        if len == 0 {
            continue;
        }
        let new = label_of(&mut old_of_new, old);
        match (types.last(), lengths.last_mut()) {
            (Some(&last), Some(l)) if last == new => *l = l.saturating_add(len),
            _ => {
                types.push(new);
                lengths.push(len);
            }
        }
    }
    if old_of_new.is_empty() {
        old_of_new.push(0);
    }
    let num_types = u16::try_from(old_of_new.len()).unwrap_or(u16::MAX);
    let split = BlockSplit {
        num_types,
        types,
        lengths,
    };
    (split, old_of_new)
}

/// The new label of wide label `old`, assigning the next free one (or the
/// last one when all 256 are taken).
fn label_of(old_of_new: &mut Vec<u16>, old: u16) -> u8 {
    if let Some(i) = old_of_new.iter().position(|&o| o == old) {
        return u8::try_from(i).unwrap_or(u8::MAX);
    }
    if old_of_new.len() < MAX_TYPES {
        old_of_new.push(old);
    }
    u8::try_from(old_of_new.len().saturating_sub(1)).unwrap_or(u8::MAX)
}

/// Rows of a wide context map (rows of `width` entries, one per wide type)
/// for the new types `old_of_new`. Missing rows are filled with tree 0.
pub(super) fn pick_rows(map: &[u16], width: usize, old_of_new: &[u16]) -> Vec<u16> {
    let mut out = checked::with_capacity(old_of_new.len().saturating_mul(width));
    for &old in old_of_new {
        let start = usize::from(old).saturating_mul(width);
        let row = map.get(start..start.saturating_add(width));
        match row {
            Some(r) => out.extend_from_slice(r),
            None => out.extend(core::iter::repeat_n(0, width)),
        }
    }
    out
}

/// Renumbers tree indices in order of first appearance (indices beyond the
/// 256 allowed share the last tree).
pub(super) fn compact_trees(map: &[u16]) -> Vec<u8> {
    let mut seen: Vec<u16> = Vec::new();
    map.iter().map(|&t| label_of(&mut seen, t)).collect()
}

/// Number of trees a context map refers to (largest index plus one).
pub(super) fn num_trees(map: &[u8]) -> u16 {
    map.iter()
        .max()
        .map_or(1, |&m| u16::from(m).saturating_add(1))
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
mod tests {
    use super::*;

    fn runs(types: &[u16], lengths: &[u32]) -> Runs {
        Runs {
            types: types.to_vec(),
            lengths: lengths.to_vec(),
        }
    }

    #[test]
    fn cut_inside_and_on_boundaries() {
        let r = runs(&[0, 1, 0], &[3, 2, 4]);
        let (a, b) = r.cut(4);
        assert_eq!((a.total(), b.total()), (4, 5));
        assert_eq!(a, runs(&[0, 1], &[3, 1]));
        assert_eq!(b, runs(&[1, 0], &[1, 4]));
        let (a, b) = r.cut(3);
        assert_eq!(a, runs(&[0], &[3]));
        assert_eq!(b, runs(&[1, 0], &[2, 4]));
        let (a, b) = r.cut(0);
        assert_eq!(a.total(), 0);
        assert_eq!(b, r);
    }

    #[test]
    fn finish_renumbers_and_joins() {
        let (s, old) = finish_split(&runs(&[5, 5, 2, 7, 2], &[1, 2, 3, 4, 5]));
        assert_eq!(s.types, vec![0, 1, 2, 1]);
        assert_eq!(s.lengths, vec![3, 3, 4, 5]);
        assert_eq!(s.num_types, 3);
        assert_eq!(old, vec![5, 2, 7]);
        let (s, old) = finish_split(&Runs::default());
        assert_eq!((s.num_types, s.types.len(), old), (1, 0, vec![0]));
    }

    #[test]
    fn finish_folds_beyond_256() {
        let types: Vec<u16> = (0..300).collect();
        let (s, old) = finish_split(&runs(&types, &vec![1; 300]));
        assert_eq!(s.num_types, 256);
        assert_eq!(old.len(), 256);
        assert_eq!(s.types.last(), Some(&255));
        assert_eq!(s.total(), 300);
    }

    #[test]
    fn trim_and_grow() {
        let mut r = runs(&[0, 1], &[2, 1]);
        r.trim_last();
        assert_eq!(r, runs(&[0], &[2]));
        r.grow_front(9);
        assert_eq!(r, runs(&[0], &[3]));
        let mut e = Runs::default();
        e.grow_front(4);
        assert_eq!(e, runs(&[4], &[1]));
    }

    #[test]
    fn rows_and_trees() {
        let map = [0u16, 1, 2, 3, 4, 5];
        assert_eq!(pick_rows(&map, 2, &[2, 0, 9]), vec![4, 5, 0, 1, 0, 0]);
        assert_eq!(compact_trees(&[7, 7, 3, 9, 3]), vec![0, 0, 1, 2, 1]);
        assert_eq!(num_trees(&[0, 2, 1]), 3);
    }
}
