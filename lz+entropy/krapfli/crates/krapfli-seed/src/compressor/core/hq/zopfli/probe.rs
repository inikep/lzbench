// SPDX-License-Identifier: MIT
//! How the short distance codes probe the distance cache, and the record of
//! one position's probes.

use crate::cast::{i32_to_usize, low_u8, u32_to_usize, usize_low_u32};
use crate::ix::at;
use crate::shared::distance::NUM_DISTANCE_SHORT_CODES;
/// One short distance code's probe of the distance cache.
#[derive(Copy, Clone)]
pub(super) struct CacheProbe {
    /// Which of the four cached distances the code reads.
    pub(super) slot: u8,
    /// What it adds to that distance.
    pub(super) offset: i8,
}

impl CacheProbe {
    /// Returns the distance this probe reads from `cache`.
    #[inline]
    pub(super) fn distance(self, cache: &[i32; 4]) -> usize {
        // The slot is always below four; the mask only spares a range check.
        let base = at(cache, usize::from(self.slot) & 3);
        // A sum past `i32::MAX` wraps negative, which the callers' range test
        // rejects like any other invalid distance.
        i32_to_usize(base.wrapping_add(i32::from(self.offset)))
    }
}

/// How each of the sixteen short distance codes reads the distance cache
/// (`kDistanceCacheIndex` and `kDistanceCacheOffset`, kept together so the
/// loop over them loads one byte pair per code).
///
/// The first four codes are the cached distances themselves, the next six are
/// the freshest one nudged by up to three either way, and the last six do the
/// same to the second freshest.
pub(super) const CACHE_PROBES: [CacheProbe; u32_to_usize(NUM_DISTANCE_SHORT_CODES)] = [
    CacheProbe { slot: 0, offset: 0 },
    CacheProbe { slot: 1, offset: 0 },
    CacheProbe { slot: 2, offset: 0 },
    CacheProbe { slot: 3, offset: 0 },
    CacheProbe {
        slot: 0,
        offset: -1,
    },
    CacheProbe { slot: 0, offset: 1 },
    CacheProbe {
        slot: 0,
        offset: -2,
    },
    CacheProbe { slot: 0, offset: 2 },
    CacheProbe {
        slot: 0,
        offset: -3,
    },
    CacheProbe { slot: 0, offset: 3 },
    CacheProbe {
        slot: 1,
        offset: -1,
    },
    CacheProbe { slot: 1, offset: 1 },
    CacheProbe {
        slot: 1,
        offset: -2,
    },
    CacheProbe { slot: 1, offset: 2 },
    CacheProbe {
        slot: 1,
        offset: -3,
    },
    CacheProbe { slot: 1, offset: 3 },
];

/// Hits [`ProbeMemo`] holds: one per short code for each of eight starts.
pub(super) const MEMO_HITS: usize = 8 * u32_to_usize(NUM_DISTANCE_SHORT_CODES);

/// Probe results of the distance caches already tried at one position.
///
/// Queued start positions reached through literals carry identical distance
/// caches; their probe sequences (codes hit, lengths found) are identical too,
/// only the prices differ, so a repeated cache replays the recorded hits.
/// Slot `k` holds start `k`'s cache, and its hits are
/// `hits[ends[k - 1]..ends[k]]`. A start finds at most one hit per short
/// code, so eight starts never fill `hits`; quality 11 queues five.
pub(crate) struct ProbeMemo {
    /// The distance cache each start probed; zeros never match a real one.
    pub(super) caches: [[i32; 4]; 8],
    /// Where each start's hits end in `hits`.
    pub(super) ends: [u8; 8],
    /// Short code, longest length before the hit, and length found.
    pub(super) hits: [(u8, u32, u32); MEMO_HITS],
}

impl ProbeMemo {
    /// Appends a hit to `slot`'s record: code `code` extended a copy of
    /// `best_len` bytes to `len`.
    #[inline]
    pub(super) fn record(&mut self, slot: usize, code: usize, best_len: usize, len: usize) {
        let end = usize::from(at(&self.ends, slot));
        if let Some(hit) = self.hits.get_mut(end) {
            // Exact: code is below 16 and both lengths came from u32 values.
            *hit = (low_u8(code), usize_low_u32(best_len), usize_low_u32(len));
            if let Some(end) = self.ends.get_mut(slot) {
                *end = end.saturating_add(1);
            }
        }
    }

    /// Where the hits of slot `k` start: the end of slot `k - 1`, or zero.
    ///
    /// For `k == 0` the index wraps past the end and reads as zero.
    #[inline]
    pub(super) fn start_of(&self, k: usize) -> usize {
        usize::from(at(&self.ends, k.wrapping_sub(1)))
    }
}

impl Default for ProbeMemo {
    fn default() -> Self {
        Self {
            caches: [[0; 4]; 8],
            ends: [0; 8],
            hits: [(0, 0, 0); MEMO_HITS],
        }
    }
}
