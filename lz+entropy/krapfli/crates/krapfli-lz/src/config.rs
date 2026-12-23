// SPDX-License-Identifier: MIT
//! Match finder configuration.

use crate::Error;

/// Largest backward distance Brotli can express with a 24-bit window: `(1 << 24) - 16`.
pub const MAX_DISTANCE: usize = (1 << 24) - 16;

/// Smallest match length this crate can report.
pub const MIN_MATCH_LEN: u32 = 2;

/// Default length cap: `1 << 24`, longer than any Brotli insert-and-copy needs.
pub const DEFAULT_MAX_LEN: u32 = 1 << 24;

/// Match finder settings.
///
/// Two settings decide exactness:
///
/// * `depth == None && nice_len == None`: **exact mode**. Every position gets the exact
///   Pareto frontier (see the crate docs).
/// * `depth == None && nice_len == Some(k)`: **nice mode**. Let `K = min(k, max_len)`.
///   The reported frontier is exactly the prefix of the exact frontier that ends with
///   its first entry whose length is at least `K` (or the whole exact frontier when no
///   entry reaches `K`). What is lost: frontier entries longer than that entry, which
///   always lie at larger distances.
/// * `depth == Some(_)`: **bounded mode**. Every reported entry is a real match, the
///   list is a valid frontier shape (strictly increasing lengths and distances, inside
///   the window, within `min_len..=max_len`), but entries may be missing or shorter
///   than in exact mode. The depth cut also permanently detaches old subtrees from the
///   search tree (as in LZMA), so later positions can lose candidates too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Config {
    /// Maximum backward distance. Must be in `1..=MAX_DISTANCE`. The effective window
    /// at position `i` is `min(i, max_distance)`.
    pub max_distance: usize,
    /// Minimum reported length. Must be at least [`MIN_MATCH_LEN`] and at most `max_len`.
    pub min_len: u32,
    /// Maximum reported length. Reported lengths are also capped at the end of the data.
    pub max_len: u32,
    /// Maximum number of tree nodes visited per position. `None` means unlimited.
    /// `Some(0)` is rejected.
    pub depth: Option<u32>,
    /// Comparisons inside the search tree stop at `min(nice_len, max_len)` bytes;
    /// a node matching that many bytes ends the search (its match is then extended to
    /// its true length for reporting). `None` means `max_len`. Must be at least `min_len`.
    pub nice_len: Option<u32>,
}

impl Default for Config {
    /// The exact configuration ([`Config::exact`]).
    fn default() -> Self {
        Self::exact()
    }
}

impl Config {
    /// Exact mode: maximum window, `min_len = 2`, `max_len = DEFAULT_MAX_LEN`,
    /// unlimited depth, no `nice_len`.
    #[must_use]
    pub const fn exact() -> Self {
        Self {
            max_distance: MAX_DISTANCE,
            min_len: MIN_MATCH_LEN,
            max_len: DEFAULT_MAX_LEN,
            depth: None,
            nice_len: None,
        }
    }

    /// A practical bounded setting: like [`Config::exact`] but `depth = 512` and
    /// `nice_len = 1024`.
    #[must_use]
    pub const fn practical() -> Self {
        Self {
            depth: Some(512),
            nice_len: Some(1024),
            ..Self::exact()
        }
    }

    /// True when the configuration guarantees the exact Pareto frontier.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.depth.is_none() && self.nice_len.is_none()
    }

    /// Checks every field against its documented range.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfig`] naming the first violated rule.
    pub fn validate(&self) -> Result<(), Error> {
        if self.max_distance == 0 || self.max_distance > MAX_DISTANCE {
            return Err(Error::InvalidConfig(
                "max_distance must be in 1..=MAX_DISTANCE",
            ));
        }
        if self.min_len < MIN_MATCH_LEN {
            return Err(Error::InvalidConfig("min_len must be at least 2"));
        }
        if self.max_len < self.min_len {
            return Err(Error::InvalidConfig("max_len must be at least min_len"));
        }
        if self.depth == Some(0) {
            return Err(Error::InvalidConfig("depth must be None or at least 1"));
        }
        if self.nice_len.is_some_and(|n| n < self.min_len) {
            return Err(Error::InvalidConfig("nice_len must be at least min_len"));
        }
        Ok(())
    }

    /// Length at which tree comparisons stop: `min(nice_len, max_len)`.
    #[must_use]
    pub(crate) fn key_len(&self) -> u32 {
        self.nice_len.map_or(self.max_len, |n| n.min(self.max_len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate() {
        assert_eq!(Config::default(), Config::exact());
        assert!(Config::exact().validate().is_ok());
        assert!(Config::practical().validate().is_ok());
        assert!(Config::exact().is_exact());
        assert!(!Config::practical().is_exact());
        assert_eq!(Config::practical().key_len(), 1024);
        assert_eq!(Config::exact().key_len(), DEFAULT_MAX_LEN);
    }

    #[test]
    fn rejects_bad_fields() {
        let base = Config::exact();
        let bad = [
            Config {
                max_distance: 0,
                ..base
            },
            Config {
                max_distance: MAX_DISTANCE + 1,
                ..base
            },
            Config { min_len: 1, ..base },
            Config {
                min_len: 10,
                max_len: 9,
                ..base
            },
            Config {
                depth: Some(0),
                ..base
            },
            Config {
                nice_len: Some(1),
                ..base
            },
        ];
        for c in bad {
            assert!(
                matches!(c.validate(), Err(Error::InvalidConfig(_))),
                "{c:?}"
            );
        }
    }

    #[test]
    fn constants_and_presets() {
        assert_eq!(MAX_DISTANCE, 16_777_200);
        assert_eq!(MIN_MATCH_LEN, 2);
        assert_eq!(DEFAULT_MAX_LEN, 16_777_216);
        let e = Config::exact();
        assert_eq!(e.max_distance, MAX_DISTANCE);
        assert_eq!((e.depth, e.nice_len), (None, None));
        let p = Config::practical();
        assert_eq!(p.depth, Some(512));
        assert_eq!(p.nice_len, Some(1024));
        assert_eq!(p.max_distance, MAX_DISTANCE);
        assert_eq!((p.min_len, p.max_len), (MIN_MATCH_LEN, DEFAULT_MAX_LEN));
    }

    #[test]
    fn exactness_needs_both_unbounded() {
        let base = Config::exact();
        let depth_only = Config {
            depth: Some(3),
            ..base
        };
        let nice_only = Config {
            nice_len: Some(8),
            ..base
        };
        assert!(!depth_only.is_exact());
        assert!(!nice_only.is_exact());
    }

    #[test]
    fn key_len_is_min_of_nice_and_max() {
        let base = Config {
            max_len: 100,
            ..Config::exact()
        };
        assert_eq!(base.key_len(), 100);
        let nice = |n| Config {
            nice_len: Some(n),
            ..base
        };
        assert_eq!(nice(40).key_len(), 40);
        assert_eq!(nice(100).key_len(), 100);
        assert_eq!(nice(500).key_len(), 100);
    }
}
