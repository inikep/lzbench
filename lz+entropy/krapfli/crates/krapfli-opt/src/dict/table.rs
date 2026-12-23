// SPDX-License-Identifier: MIT
//! The dictionary references of every position of one meta-block, found once
//! and reused by all of its parses (each parse would otherwise search the
//! dictionary again at every position).

use crate::parse::{DictMatch, DictMatcher, reproduces};
use crate::types::Error;
use core::ops::Range;

/// The references `inner` finds at each position of a range of `data` that
/// reproduce the data there, stored as compressed sparse rows (as
/// [`krapfli_lz::MatchTable`] stores frontiers).
pub(crate) struct DictTable<'a> {
    inner: &'a dyn DictMatcher,
    /// The data the rows were found in; other data goes to `inner`.
    data: &'a [u8],
    start: usize,
    /// Row `k` (position `start + k`) is `matches[offsets[k]..offsets[k + 1]]`.
    offsets: Vec<u32>,
    matches: Vec<DictMatch>,
}

impl<'a> DictTable<'a> {
    /// The references of `inner` at every position of `range` in `data`,
    /// or `None` as soon as there are more than `max_matches` of them (the
    /// table is a cache: without it the parser asks `inner` at every
    /// position and finds the same references).
    ///
    /// # Errors
    /// [`Error::AllocationFailed`] if the rows cannot be stored.
    pub(crate) fn build(
        inner: &'a dyn DictMatcher,
        data: &'a [u8],
        range: Range<usize>,
        max_matches: usize,
    ) -> Result<Option<Self>, Error> {
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(range.len().saturating_add(1))
            .map_err(|_| Error::AllocationFailed)?;
        offsets.push(0);
        let start = range.start;
        let mut matches = Vec::new();
        let mut row = Vec::new();
        for pos in range {
            row.clear();
            inner.matches_at(data, pos, &mut row);
            matches.extend(row.iter().filter(|m| reproduces(data, pos, m)));
            if matches.len() > max_matches {
                return Ok(None);
            }
            offsets.push(u32::try_from(matches.len()).map_err(|_| Error::AllocationFailed)?);
        }
        Ok(Some(Self {
            inner,
            data,
            start,
            offsets,
            matches,
        }))
    }

    /// The stored references of `pos`, if `pos` is in the range.
    fn row(&self, pos: usize) -> Option<&[DictMatch]> {
        let k = pos.checked_sub(self.start)?;
        let lo = usize::try_from(*self.offsets.get(k)?).ok()?;
        let hi = usize::try_from(*self.offsets.get(k.checked_add(1)?)?).ok()?;
        self.matches.get(lo..hi)
    }
}

impl DictMatcher for DictTable<'_> {
    /// Appends what `inner` appends.
    fn matches_at(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>) {
        self.inner.matches_at(data, pos, out);
    }

    /// Appends the stored row for the same data and a position in the range
    /// (the references of `inner` that reproduce the data, in its order) and
    /// returns true; otherwise appends `inner`'s answer and returns false.
    fn checked_matches_at(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>) -> bool {
        match self.row(pos).filter(|_| core::ptr::eq(data, self.data)) {
            Some(row) => {
                out.extend_from_slice(row);
                true
            }
            None => self.inner.checked_matches_at(data, pos, out),
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!`"
)]
mod tests {
    use super::*;
    use crate::dict::DictIndex;

    #[test]
    fn rows_match_the_index() {
        let index = DictIndex::shared().unwrap();
        let data = b"xx Hello, the world of the time and \xc2\xa0People. The end";
        let table = DictTable::build(index, data, 3..40, usize::MAX)
            .unwrap()
            .unwrap();
        let all = table.matches.len();
        assert!(all > 1);
        assert!(DictTable::build(index, data, 3..40, all).unwrap().is_some());
        assert!(
            DictTable::build(index, data, 3..40, all - 1)
                .unwrap()
                .is_none()
        );
        let other = data.to_vec();
        let seed = DictMatch {
            len: 1,
            copy_len: 2,
            word_offset: 3,
        };
        for pos in 0..data.len() + 2 {
            let mut want = vec![seed];
            DictMatcher::matches_at(index, data, pos, &mut want);
            let mut got = vec![seed];
            DictMatcher::matches_at(&table, data, pos, &mut got);
            assert_eq!(got, want, "pos {pos}");
            // Checked rows: the reproducing references, in order.
            let mut checked = vec![seed];
            let trusted = table.checked_matches_at(data, pos, &mut checked);
            assert_eq!(trusted, (3..40).contains(&pos), "pos {pos}");
            let kept: Vec<DictMatch> = want
                .iter()
                .skip(1)
                .filter(|m| !trusted || reproduces(data, pos, m))
                .copied()
                .collect();
            assert_eq!(checked[1..], kept[..], "pos {pos}");
            let mut other_data = vec![seed];
            assert!(!table.checked_matches_at(&other, pos, &mut other_data));
            assert_eq!(other_data, want, "pos {pos}");
        }
    }
}
