// SPDX-License-Identifier: MIT
//! A sliding match table: the frontiers of a moving range of positions, built
//! incrementally by one finder, so that memory is bounded by the range size.

use core::ops::Range;

use crate::checked;
use crate::{Config, Error, Match, MatchFinder};

/// Frontiers of a range of positions that only moves forward.
///
/// [`MatchWindow::slide`] drops the positions before the new range and runs
/// the finder up to its end, so each position is searched once however the
/// ranges overlap. The frontiers are the same as those of a [`crate::MatchTable`]
/// built over the same data and range, except that the finder only indexes
/// history from `start - max_distance` (older positions are outside the window
/// anyway; in bounded mode this can change which nodes the depth cut visits).
///
/// Memory: the finder (about 8 bytes per byte of
/// `min(max_distance, data.len())`), plus 4 bytes per position in the current
/// range and 8 bytes per stored match.
pub struct MatchWindow<'a> {
    finder: MatchFinder<'a>,
    /// Absolute position of the finder's position 0.
    base: usize,
    /// Absolute position of the first stored frontier.
    start: usize,
    offsets: Vec<u32>,
    matches: Vec<Match>,
}

impl core::fmt::Debug for MatchWindow<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MatchWindow")
            .field("range", &self.range())
            .field("matches", &self.matches.len())
            .finish_non_exhaustive()
    }
}

impl<'a> MatchWindow<'a> {
    /// An empty window at absolute position `start` of `data`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if `start > data.len()`, and any error of
    /// [`MatchFinder::new`] or [`MatchFinder::skip`].
    pub fn new(data: &'a [u8], start: usize, config: Config) -> Result<Self, Error> {
        if start > data.len() {
            return Err(Error::OutOfRange);
        }
        let base = start.saturating_sub(config.max_distance);
        let slice = data.get(base..).ok_or(Error::OutOfRange)?;
        let mut finder = MatchFinder::new(slice, config)?;
        finder.skip(start.saturating_sub(base))?;
        let mut offsets = Vec::new();
        offsets
            .try_reserve(1)
            .map_err(|_| Error::AllocationFailed)?;
        offsets.push(0);
        Ok(Self {
            finder,
            base,
            start,
            offsets,
            matches: Vec::new(),
        })
    }

    /// The positions whose frontiers are stored.
    #[must_use]
    pub fn range(&self) -> Range<usize> {
        let count = self.offsets.len().saturating_sub(1);
        self.start..self.start.saturating_add(count)
    }

    /// Makes the window hold the positions of `range` (and any later positions
    /// stored by an earlier call, whose frontiers are kept).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if `range` is reversed, starts before the current
    /// range, or ends past the data (nothing changes), and
    /// [`Error::AllocationFailed`] if the window cannot grow.
    pub fn slide(&mut self, range: Range<usize>) -> Result<(), Error> {
        let data_end = self
            .base
            .saturating_add(self.finder.position())
            .saturating_add(self.finder.remaining());
        if range.start > range.end || range.start < self.start || range.end > data_end {
            return Err(Error::OutOfRange);
        }
        self.drop_before(range.start)?;
        let mut at = self.range().end;
        while at < range.end {
            self.finder.next_matches(&mut self.matches)?;
            let end = u32::try_from(self.matches.len()).map_err(|_| Error::InputTooLarge)?;
            self.offsets
                .try_reserve(1)
                .map_err(|_| Error::AllocationFailed)?;
            self.offsets.push(end);
            at = at.saturating_add(1);
        }
        Ok(())
    }

    /// Drops stored positions before `pos`; skips the finder to `pos` if it is
    /// past the stored range.
    fn drop_before(&mut self, pos: usize) -> Result<(), Error> {
        let stored_end = self.range().end;
        if pos >= stored_end {
            self.finder.skip(pos.saturating_sub(stored_end))?;
            self.matches.clear();
            self.offsets.truncate(1);
            if let Some(first) = self.offsets.first_mut() {
                *first = 0;
            }
            self.start = pos;
            return Ok(());
        }
        let k = pos.saturating_sub(self.start);
        let cut = self.offsets.get(k).copied().unwrap_or(0);
        let cut_len = usize::try_from(cut).map_err(|_| Error::InvariantViolated)?;
        checked::remove_front(&mut self.matches, cut_len);
        checked::remove_front(&mut self.offsets, k);
        for o in &mut self.offsets {
            *o = o.saturating_sub(cut);
        }
        self.start = pos;
        Ok(())
    }

    /// The frontier of `pos`, or an empty slice outside [`MatchWindow::range`].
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

    /// Bytes of heap memory held, including the finder.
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
            .saturating_add(self.finder.heap_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatchTable;

    fn sample() -> Vec<u8> {
        let mut v = Vec::new();
        let mut x = 7u32;
        for _ in 0..3000 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let b = u8::try_from((x >> 16) % 4).unwrap_or(0);
            v.push(b'a'.saturating_add(b));
        }
        v
    }

    #[test]
    fn sliding_matches_table() {
        let data = sample();
        for cfg in [
            Config::exact(),
            Config {
                max_distance: 100,
                ..Config::exact()
            },
        ] {
            let table = MatchTable::build(&data, 500..3000, cfg).unwrap();
            let mut w = MatchWindow::new(&data, 500, cfg).unwrap();
            for (lo, hi) in [
                (500, 900),
                (700, 1500),
                (1500, 1500),
                (1800, 2600),
                (2600, 3000),
            ] {
                w.slide(lo..hi).unwrap();
                assert_eq!(w.range(), lo..hi);
                assert!((lo..hi).all(|p| w.get(p) == table.get(p)));
                assert_eq!(w.get(hi), &[]);
                assert_eq!(w.get(lo.wrapping_sub(1)), &[]);
            }
            assert!(w.heap_bytes() > 0);
            assert!(format!("{w:?}").contains("MatchWindow"));
        }
    }

    #[test]
    fn heap_bytes_counts_the_finder_offsets_and_matches() {
        let data = sample();
        let mut w = MatchWindow::new(&data, 0, Config::exact()).unwrap();
        let empty = w.heap_bytes();
        assert!(empty >= w.finder.heap_bytes());
        w.slide(0..1500).unwrap();
        assert!(w.matches.len() > 100);
        let floor = w.finder.heap_bytes()
            + w.offsets.len() * core::mem::size_of::<u32>()
            + w.matches.len() * core::mem::size_of::<Match>();
        assert!(w.heap_bytes() >= floor);
        assert!(w.heap_bytes() > empty);
    }

    #[test]
    fn rejects_backward_slides() {
        let data = sample();
        let mut w = MatchWindow::new(&data, 10, Config::exact()).unwrap();
        w.slide(20..40).unwrap();
        assert_eq!(w.slide(15..40), Err(Error::OutOfRange));
        let reversed = core::ops::Range { start: 30, end: 20 };
        assert_eq!(w.slide(reversed), Err(Error::OutOfRange));
        assert_eq!(w.slide(30..3001), Err(Error::OutOfRange));
        assert_eq!(w.range(), 20..40);
        assert!(MatchWindow::new(&data, 3001, Config::exact()).is_err());
    }
}
