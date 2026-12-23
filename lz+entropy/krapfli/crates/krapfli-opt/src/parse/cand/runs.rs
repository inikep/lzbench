// SPDX-License-Identifier: MIT
//! Match lengths at short code distances, remembered per position and
//! carried from one position to the next.

use krapfli_lz::longest_match_at_distance;

/// Slots of the direct-mapped table.
const SLOTS: usize = 64;

/// A remembered match length at one position and distance.
#[derive(Debug, Clone, Copy, Default)]
struct Run {
    /// Backward distance (0: empty slot).
    dist: u32,
    /// Absolute position.
    abs: usize,
    /// Comparison limit the length was computed under.
    limit: u32,
    /// Match length under `limit`.
    len: u32,
    /// Match length without a limit (valid when `exact`).
    true_len: u32,
    /// True when the match ended before the limit.
    exact: bool,
}

/// A direct-mapped table of recent match lengths by distance.
#[derive(Debug, Clone)]
pub(super) struct RunTable([Run; SLOTS]);

impl Default for RunTable {
    fn default() -> Self {
        Self([Run::default(); SLOTS])
    }
}

impl RunTable {
    /// [`longest_match_at_distance`]`(data, abs, dist, limit)`, reusing the
    /// length found at the same position and limit, or the one found at
    /// `abs - 1`: a match that ended at a mismatch (or the end of the data)
    /// before its limit is exactly one byte shorter one position later.
    pub(super) fn len(&mut self, data: &[u8], abs: usize, dist: u32, limit: u32) -> u32 {
        let slot = usize::try_from(dist).unwrap_or(0) % SLOTS;
        let prev = self.0.get(slot).copied().unwrap_or_default();
        if prev.dist == dist && prev.abs == abs && prev.limit == limit {
            return prev.len;
        }
        let carried = prev.dist == dist
            && prev.exact
            && prev.true_len >= 1
            && prev.abs.checked_add(1) == Some(abs);
        let (len, true_len, exact) = if carried {
            let t = prev.true_len.saturating_sub(1);
            (t.min(limit), t, true)
        } else {
            let len = longest_match_at_distance(
                data,
                abs,
                usize::try_from(dist).unwrap_or(usize::MAX),
                usize::try_from(limit).unwrap_or(0),
            );
            let len = u32::try_from(len).unwrap_or(0);
            (len, len, len < limit)
        };
        if let Some(r) = self.0.get_mut(slot) {
            *r = Run {
                dist,
                abs,
                limit,
                len,
                true_len,
                exact,
            };
        }
        len
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    #[test]
    fn carried_lengths_equal_direct_lengths() {
        let mut data = Vec::new();
        for i in 0u32..4000 {
            let x = i.wrapping_mul(2_654_435_761) >> 29;
            data.push(if i % 97 < 60 {
                b'a'
            } else {
                b'a' + u8::try_from(x).unwrap()
            });
        }
        for &(dist, limit) in &[(1u32, 5000u32), (3, 40), (7, 1), (64, 200), (65, 3)] {
            let mut t = RunTable::default();
            for abs in usize::try_from(dist).unwrap()..data.len() {
                let lim = limit.min(u32::try_from(data.len() - abs).unwrap());
                let want = longest_match_at_distance(
                    &data,
                    abs,
                    usize::try_from(dist).unwrap(),
                    usize::try_from(lim).unwrap(),
                );
                assert_eq!(t.len(&data, abs, dist, lim), u32::try_from(want).unwrap());
                // Asking again at the same position gives the same answer.
                assert_eq!(t.len(&data, abs, dist, lim), u32::try_from(want).unwrap());
            }
        }
    }

    #[test]
    fn a_length_is_reused_only_under_the_same_limit() {
        let data = b"abcabcabcabcabcabcx";
        let mut t = RunTable::default();
        assert_eq!(t.len(data, 3, 3, 100), 15);
        assert_eq!(t.len(data, 3, 3, 4), 4);
        assert_eq!(t.len(data, 3, 3, 100), 15);
    }
}
