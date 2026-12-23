// SPDX-License-Identifier: MIT
//! Precomputed match lists for a range of positions, stored in CSR form.

use core::ops::Range;

use crate::{Config, Error, Match, MatchFinder};

/// Frontiers for every position in `range`, stored as compressed sparse rows:
/// `matches[offsets[k]..offsets[k + 1]]` is the frontier of position `range.start + k`.
///
/// History before `range.start` (from `range.start - max_distance` on) is indexed, so
/// matches may reach back into it, but not reported. In exact and nice modes the
/// result equals running the finder from position 0; in bounded mode the depth cut can
/// differ because nodes older than the window are never in the tree. Memory: 4 bytes per position in the range plus 8 bytes per match,
/// on top of the transient finder used while building.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchTable {
    start: usize,
    offsets: Vec<u32>,
    matches: Vec<Match>,
}

impl MatchTable {
    /// Runs a [`MatchFinder`] over `data`, skipping `0..range.start` and recording the
    /// frontier of every position in `range`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if `range` is not inside `0..=data.len()` or is reversed,
    /// [`Error::InputTooLarge`] if the total number of matches exceeds `u32::MAX`, and
    /// any error from [`MatchFinder::new`] or the finder methods.
    pub fn build(data: &[u8], range: Range<usize>, config: Config) -> Result<Self, Error> {
        Self::build_capped(data, range, config, usize::MAX)?.ok_or(Error::InputTooLarge)
    }

    /// As [`MatchTable::build`], but gives up and returns `Ok(None)` as soon as
    /// more than `max_matches` matches would be stored, so the caller can
    /// bound the table's memory before knowing how many matches the data has.
    ///
    /// # Errors
    ///
    /// As [`MatchTable::build`].
    pub fn build_capped(
        data: &[u8],
        range: Range<usize>,
        config: Config,
        max_matches: usize,
    ) -> Result<Option<Self>, Error> {
        if range.start > range.end || range.end > data.len() {
            return Err(Error::OutOfRange);
        }
        // History older than the window can never match, so indexing starts
        // `max_distance` bytes before the range.
        let base = range.start.saturating_sub(config.max_distance);
        let slice = data.get(base..).ok_or(Error::OutOfRange)?;
        let mut finder = MatchFinder::new(slice, config)?;
        finder.skip(range.start.saturating_sub(base))?;
        let count = range.end.saturating_sub(range.start);
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(count.saturating_add(1))
            .map_err(|_| Error::AllocationFailed)?;
        offsets.push(0);
        let mut matches = Vec::new();
        if max_matches < usize::MAX {
            // The whole allowance up front, so the vector never doubles past it.
            matches
                .try_reserve_exact(max_matches)
                .map_err(|_| Error::AllocationFailed)?;
        }
        for _ in range {
            finder.next_matches(&mut matches)?;
            if matches.len() > max_matches {
                return Ok(None);
            }
            let end = u32::try_from(matches.len()).map_err(|_| Error::InputTooLarge)?;
            offsets.push(end);
        }
        Ok(Some(Self {
            start: base.saturating_add(finder.position()).saturating_sub(count),
            offsets,
            matches,
        }))
    }

    /// The positions covered.
    #[must_use]
    pub fn range(&self) -> Range<usize> {
        self.start
            ..self
                .start
                .saturating_add(self.offsets.len().saturating_sub(1))
    }

    /// The frontier of `pos`, or an empty slice when `pos` is outside [`MatchTable::range`].
    #[must_use]
    pub fn get(&self, pos: usize) -> &[Match] {
        let Some(k) = pos.checked_sub(self.start) else {
            return &[];
        };
        let bounds = self
            .offsets
            .get(k)
            .zip(self.offsets.get(k.saturating_add(1)));
        let Some((&lo, &hi)) = bounds else {
            return &[];
        };
        let (Ok(lo), Ok(hi)) = (usize::try_from(lo), usize::try_from(hi)) else {
            return &[];
        };
        self.matches.get(lo..hi).unwrap_or(&[])
    }

    /// Total number of stored matches.
    #[must_use]
    pub fn total_matches(&self) -> usize {
        self.matches.len()
    }

    /// Bytes of heap memory held.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let offs = self
            .offsets
            .capacity()
            .saturating_mul(core::mem::size_of::<u32>());
        let ms = self
            .matches
            .capacity()
            .saturating_mul(core::mem::size_of::<Match>());
        offs.saturating_add(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_ranges() {
        let data = b"abcabc";
        let reversed = Range { start: 4, end: 2 };
        assert_eq!(
            MatchTable::build(data, reversed, Config::exact()),
            Err(Error::OutOfRange)
        );
        assert_eq!(
            MatchTable::build(data, 0..7, Config::exact()),
            Err(Error::OutOfRange)
        );
    }

    #[test]
    fn get_outside_range_is_empty() {
        let data = b"abcabcabc";
        let t = MatchTable::build(data, 3..6, Config::exact()).unwrap();
        assert_eq!(t.range(), 3..6);
        assert_eq!(t.get(0), []);
        assert_eq!(t.get(6), []);
        assert_eq!(t.get(3), [Match { len: 6, dist: 3 }]);
        assert_eq!(t.total_matches(), 3);
        assert!(t.heap_bytes() > 0);
        let empty = MatchTable::build(data, 9..9, Config::exact()).unwrap();
        assert_eq!(empty.range(), 9..9);
        assert_eq!(empty.total_matches(), 0);
    }

    #[test]
    fn capped_build_gives_up_past_the_cap() {
        let data = b"abcabcabcabcabcabc";
        let full = MatchTable::build(data, 0..18, Config::exact()).unwrap();
        let n = full.total_matches();
        assert!(n > 2);
        let same = MatchTable::build_capped(data, 0..18, Config::exact(), n).unwrap();
        assert_eq!(same, Some(full));
        let over = MatchTable::build_capped(data, 0..18, Config::exact(), n - 1).unwrap();
        assert_eq!(over, None);
        assert_eq!(
            MatchTable::build_capped(data, 0..19, Config::exact(), 1),
            Err(Error::OutOfRange)
        );
    }

    #[test]
    fn heap_bytes_covers_offsets_and_matches() {
        let data = b"abcabcabc";
        let t = MatchTable::build(data, 3..6, Config::exact()).unwrap();
        let offsets = 4 * (3 + 1);
        let matches = core::mem::size_of::<Match>() * t.total_matches();
        assert_eq!(t.total_matches(), 3);
        assert!(t.heap_bytes() >= offsets + matches, "{}", t.heap_bytes());
        let bigger = MatchTable::build(data, 0..9, Config::exact()).unwrap();
        assert!(bigger.heap_bytes() > t.heap_bytes());
    }

    #[test]
    fn a_capped_build_reserves_its_whole_allowance_up_front() {
        let data = b"abcabcabc";
        let table = MatchTable::build_capped(data, 0..9, Config::exact(), 5000)
            .unwrap()
            .unwrap();
        assert!(table.matches.capacity() >= 5000);
    }
}
