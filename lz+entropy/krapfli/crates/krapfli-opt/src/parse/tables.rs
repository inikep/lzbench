// SPDX-License-Identifier: MIT
//! Match tables shared by the optimizer calls of one input.
//!
//! A [`MatchTable`] is a pure function of the bytes it indexes (from
//! `max_distance` before the meta-block to its end), the meta-block range,
//! and the match finder configuration. The screening run and the full effort
//! run of a seed, the seeds with equal meta-block boundaries, and the tiers
//! of one run therefore often build the same table. A [`MatchTableCache`]
//! builds each one once: an entry is reused only when the range and the
//! configuration are equal and the indexed bytes compare equal, so a cached
//! table is always the table a fresh build would return.

use crate::types::Error;
use core::ops::Range;
use krapfli_lz::{Config, MatchTable};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Default bound of the bytes a cache keeps (tables and indexed bytes).
pub const DEFAULT_CACHE_BYTES: usize = 256 << 20;

/// Bytes of a table, estimated before it is built (the bound the memory
/// budget uses for one meta-block byte).
const TABLE_BYTES_PER_BYTE: usize = 64;

/// A built (or failed) table, shared by every caller that asked for it.
type Cell = Arc<OnceLock<Result<Arc<MatchTable>, Error>>>;

/// One cached table and what it was built from.
#[derive(Debug)]
struct Entry {
    range: Range<usize>,
    config: Config,
    /// The bytes the table indexes: `data[base..range.end]`.
    bytes: Vec<u8>,
    /// Bytes counted against the bound.
    cost: usize,
    cell: Cell,
}

/// Match tables built for one run, reused across optimizer calls and threads.
/// Output never depends on whether a cache is given.
#[derive(Debug)]
pub struct MatchTableCache {
    entries: Mutex<VecDeque<Entry>>,
    limit: usize,
}

impl Default for MatchTableCache {
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_BYTES)
    }
}

impl MatchTableCache {
    /// An empty cache that keeps at most about `limit` bytes; the oldest
    /// entries are dropped first (tables still in use stay alive until their
    /// last user is done).
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            entries: Mutex::new(VecDeque::new()),
            limit,
        }
    }

    /// Number of tables held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether no table is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The table [`MatchTable::build`] returns for `(data, range, config)`,
    /// built at most once while it stays in the cache. Concurrent callers
    /// asking for the same table wait for one build.
    ///
    /// # Errors
    ///
    /// As [`MatchTable::build`] (a failed build is cached too, since it would
    /// fail the same way again), or [`Error::AllocationFailed`].
    pub fn get(
        &self,
        data: &[u8],
        range: Range<usize>,
        config: Config,
    ) -> Result<Arc<MatchTable>, Error> {
        let base = range.start.saturating_sub(config.max_distance);
        let Some(bytes) = data.get(base..range.end) else {
            return Ok(Arc::new(MatchTable::build(data, range, config)?));
        };
        let cell = self.cell(bytes, &range, config)?;
        cell.get_or_init(|| {
            MatchTable::build(data, range, config)
                .map(Arc::new)
                .map_err(Error::from)
        })
        .clone()
    }

    /// The cell of the entry for `(bytes, range, config)`, created (and older
    /// entries dropped to stay within the bound) if there is none.
    fn cell(&self, bytes: &[u8], range: &Range<usize>, config: Config) -> Result<Cell, Error> {
        let mut entries = self.lock();
        let found = entries
            .iter()
            .find(|e| e.range == *range && e.config == config && e.bytes == bytes);
        if let Some(e) = found {
            return Ok(Arc::clone(&e.cell));
        }
        let len = range.end.saturating_sub(range.start);
        let cost = len
            .saturating_mul(TABLE_BYTES_PER_BYTE)
            .saturating_add(bytes.len());
        let mut held: usize = entries
            .iter()
            .map(|e| e.cost)
            .fold(0, usize::saturating_add);
        while held.saturating_add(cost) > self.limit {
            let Some(old) = entries.pop_front() else {
                break;
            };
            held = held.saturating_sub(old.cost);
        }
        let cell = Cell::default();
        if cost <= self.limit {
            let mut copy = Vec::new();
            copy.try_reserve_exact(bytes.len())
                .map_err(|_| Error::AllocationFailed)?;
            copy.extend_from_slice(bytes);
            entries
                .try_reserve(1)
                .map_err(|_| Error::AllocationFailed)?;
            entries.push_back(Entry {
                range: range.clone(),
                config,
                bytes: copy,
                cost,
                cell: Arc::clone(&cell),
            });
        }
        Ok(cell)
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

    fn data() -> Vec<u8> {
        b"abracadabra abracadabra, cadabra abra".repeat(20)
    }

    #[test]
    fn cached_tables_equal_fresh_builds() {
        let data = data();
        let cache = MatchTableCache::default();
        let config = Config::practical();
        for range in [0..data.len(), 100..400, 100..400, 0..data.len()] {
            let fresh = MatchTable::build(&data, range.clone(), config).unwrap();
            let got = cache.get(&data, range, config).unwrap();
            assert_eq!(*got, fresh);
        }
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn different_bytes_or_config_are_not_reused() {
        let data = data();
        let mut other = data.clone();
        other[150] ^= 1;
        let cache = MatchTableCache::default();
        let config = Config::practical();
        let a = cache.get(&data, 200..300, config).unwrap();
        let b = cache.get(&other, 200..300, config).unwrap();
        assert_eq!(*b, MatchTable::build(&other, 200..300, config).unwrap());
        assert!(!Arc::ptr_eq(&a, &b));
        let small = Config {
            max_distance: 50,
            ..config
        };
        let c = cache.get(&data, 200..300, small).unwrap();
        assert_eq!(*c, MatchTable::build(&data, 200..300, small).unwrap());
        assert_eq!(cache.len(), 3);
        // A change outside the indexed bytes (before `start - max_distance`)
        // does not matter.
        let mut far = data.clone();
        far[10] ^= 1;
        let d = cache.get(&far, 200..300, small).unwrap();
        assert!(Arc::ptr_eq(&c, &d));
    }

    #[test]
    fn the_bound_drops_old_entries() {
        let data = data();
        let config = Config::practical();
        let cache = MatchTableCache::new(100 * TABLE_BYTES_PER_BYTE + 500);
        cache.get(&data, 300..400, config).unwrap();
        assert_eq!(cache.len(), 1);
        cache.get(&data, 400..500, config).unwrap();
        assert_eq!(cache.len(), 1);
        let none = MatchTableCache::new(0);
        let t = none.get(&data, 300..400, config).unwrap();
        assert_eq!(*t, MatchTable::build(&data, 300..400, config).unwrap());
        assert!(none.is_empty());
    }

    #[test]
    fn entries_that_fill_the_bound_exactly_are_kept() {
        let data = data();
        let config = Config {
            max_distance: 50,
            ..Config::practical()
        };
        // Each entry: 100 positions and 150 indexed bytes.
        let cost = 100 * TABLE_BYTES_PER_BYTE + 150;
        let cache = MatchTableCache::new(2 * cost);
        assert!(cache.is_empty());
        cache.get(&data, 200..300, config).unwrap();
        assert!(!cache.is_empty());
        cache.get(&data, 300..400, config).unwrap();
        assert_eq!(cache.len(), 2);
        cache.get(&data, 400..500, config).unwrap();
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn errors_are_returned() {
        let data = data();
        let cache = MatchTableCache::default();
        assert!(
            cache
                .get(&data, 0..data.len() + 1, Config::practical())
                .is_err()
        );
        let bad = Config {
            max_distance: 0,
            ..Config::practical()
        };
        assert!(cache.get(&data, 0..10, bad).is_err());
        assert!(cache.get(&data, 0..10, bad).is_err());
    }
}
