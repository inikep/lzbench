// SPDX-License-Identifier: MIT
//! The streaming match finder.

use crate::search::{Index, Limits, Visit};
use crate::tree::EMPTY;
use crate::{Config, Error, Match};

/// Streaming match finder over one input buffer.
///
/// Positions are processed strictly left to right. At each position the caller
/// either asks for the frontier ([`MatchFinder::next_matches`]) or skips it
/// ([`MatchFinder::skip`]); both insert the position into the index in exactly the
/// same way, so skipping never changes the matches reported later.
pub struct MatchFinder<'a> {
    data: &'a [u8],
    config: Config,
    pos: usize,
    index: Index,
}

impl core::fmt::Debug for MatchFinder<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MatchFinder")
            .field("len", &self.data.len())
            .field("config", &self.config)
            .field("pos", &self.pos)
            .finish_non_exhaustive()
    }
}

/// Appends the frontier contained in `path` to `out`.
///
/// `path` lists visited nodes in strictly increasing distance. An entry is kept when
/// its length is at least `min_len` and longer than every earlier kept entry, so the
/// output has strictly increasing lengths and distances and, for each length tier,
/// the smallest distance among the visited nodes.
///
/// # Errors
///
/// [`Error::AllocationFailed`] if `out` cannot grow.
fn append_frontier(path: &[Visit], min_len: u32, out: &mut Vec<Match>) -> Result<(), Error> {
    let mut best = 0u32;
    let mut last_dist = 0u32;
    for v in path {
        if v.len >= min_len && v.len > best && v.dist > last_dist {
            out.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
            out.push(Match {
                len: v.len,
                dist: v.dist,
            });
            best = v.len;
            last_dist = v.dist;
        }
    }
    Ok(())
}

impl<'a> MatchFinder<'a> {
    /// Creates a finder positioned at 0.
    ///
    /// Memory: about 8 bytes per byte of `min(data.len(), max_distance + 1)` plus a
    /// fixed 256 KiB of bucket roots, all allocated fallibly here.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] for a bad config, [`Error::InputTooLarge`] if
    /// `data.len() >= u32::MAX`, [`Error::AllocationFailed`] if allocation fails.
    pub fn new(data: &'a [u8], config: Config) -> Result<Self, Error> {
        config.validate()?;
        let n = u32::try_from(data.len()).map_err(|_| Error::InputTooLarge)?;
        if n == EMPTY {
            return Err(Error::InputTooLarge);
        }
        Ok(Self {
            data,
            config,
            pos: 0,
            index: Index::new(data.len(), config.max_distance)?,
        })
    }

    /// The next position to be processed. Equals `data.len()` when finished.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Number of positions not yet processed.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// True when every position has been processed.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.remaining() == 0
    }

    /// The configuration in use.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Bytes of heap memory currently held by the index (not counting caller buffers).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.index.heap_bytes()
    }

    /// Appends the frontier for the current position to `out` and advances by one.
    ///
    /// The appended entries have strictly increasing `len` and strictly increasing
    /// `dist`, `min_len <= len <= min(max_len, remaining)`, and
    /// `1 <= dist <= min(position, max_distance)`. See the crate docs for which entries
    /// are guaranteed in each mode. Existing contents of `out` are kept.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when already finished (nothing changes), and
    /// [`Error::AllocationFailed`] if `out` or the index cannot grow.
    pub fn next_matches(&mut self, out: &mut Vec<Match>) -> Result<(), Error> {
        self.advance()?;
        append_frontier(self.index.path(), self.config.min_len, out)
    }

    /// Inserts the next `n` positions into the index without reporting matches.
    ///
    /// Equivalent, for all later output, to calling [`MatchFinder::next_matches`] `n`
    /// times and discarding the results.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if fewer than `n` positions remain (nothing changes),
    /// [`Error::AllocationFailed`] if the index cannot grow.
    pub fn skip(&mut self, n: usize) -> Result<(), Error> {
        if n > self.remaining() {
            return Err(Error::OutOfRange);
        }
        for _ in 0..n {
            self.advance()?;
        }
        Ok(())
    }

    /// Inserts the current position and advances.
    fn advance(&mut self) -> Result<(), Error> {
        if self.is_finished() {
            return Err(Error::OutOfRange);
        }
        let lim = Limits::at(&self.config, self.data.len(), self.pos);
        self.index.insert(self.data, self.pos, &lim)?;
        self.pos = self.pos.checked_add(1).ok_or(Error::InvariantViolated)?;
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use super::*;

    #[test]
    fn frontier_filtering() {
        let path = [
            Visit { dist: 1, len: 1 },
            Visit { dist: 2, len: 3 },
            Visit { dist: 3, len: 3 },
            Visit { dist: 4, len: 2 },
            Visit { dist: 9, len: 7 },
        ];
        let mut out = vec![];
        append_frontier(&path, 2, &mut out).unwrap();
        assert_eq!(out, [Match { len: 3, dist: 2 }, Match { len: 7, dist: 9 }]);
        out.clear();
        append_frontier(&path, 4, &mut out).unwrap();
        assert_eq!(out, [Match { len: 7, dist: 9 }]);
    }

    #[test]
    fn finished_finder_reports_out_of_range() {
        let mut f = MatchFinder::new(b"ab", Config::exact()).unwrap();
        let mut out = vec![];
        f.next_matches(&mut out).unwrap();
        f.next_matches(&mut out).unwrap();
        assert!(f.is_finished());
        assert_eq!(f.next_matches(&mut out), Err(Error::OutOfRange));
        assert_eq!(f.skip(1), Err(Error::OutOfRange));
        assert_eq!(f.skip(0), Ok(()));
        assert_eq!(out, []);
        assert!(format!("{f:?}").contains("MatchFinder"));
        assert!(f.heap_bytes() > 0);
        assert_eq!(f.config(), &Config::exact());
    }

    #[test]
    fn frontier_requires_strictly_increasing_distance() {
        let mut out = vec![];
        append_frontier(&[Visit { dist: 0, len: 5 }], 2, &mut out).unwrap();
        assert_eq!(out, []);
        let path = [
            Visit { dist: 3, len: 4 },
            Visit { dist: 3, len: 6 },
            Visit { dist: 4, len: 6 },
            Visit { dist: 5, len: 2 },
        ];
        append_frontier(&path, 2, &mut out).unwrap();
        assert_eq!(out, [Match { len: 4, dist: 3 }, Match { len: 6, dist: 4 }]);
    }

    #[test]
    fn config_and_heap_accessors_report_real_values() {
        let cfg = Config::practical();
        let data = b"abracadabra abracadabra abracadabra";
        let mut f = MatchFinder::new(data, cfg).unwrap();
        assert_eq!(f.config(), &cfg);
        assert_eq!(f.config().depth, Some(512));
        let before = f.heap_bytes();
        // Bucket roots alone are 65536 u32 words.
        assert!(before >= 4 * 65_536, "{before}");
        let mut out = vec![];
        for _ in 0..data.len() {
            f.next_matches(&mut out).unwrap();
        }
        assert!(f.heap_bytes() > before);
        assert_eq!(f.heap_bytes(), f.index.heap_bytes());
    }
}
