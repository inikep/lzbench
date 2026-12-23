// SPDX-License-Identifier: MIT
//! Types shared by all optimizers.

use krapfli::ir::Stream;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// How much work the optimizers may spend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effort {
    /// Abstract effort level: 1 is cheap, 10 moderate, 100 extreme, 1000 research grade.
    /// Optimizers scale iteration counts and candidate limits from this value.
    pub level: u32,
    /// Seed for every randomized decision. Equal seeds give equal output.
    pub seed: u64,
}

impl Default for Effort {
    fn default() -> Self {
        Self { level: 10, seed: 0 }
    }
}

/// Limits and choices of one [`crate::optimize_stream_with_options`] run.
///
/// The default has no limits and runs the whole chain of tiers, which is what
/// [`crate::optimize_stream`] does.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Start no new tier, meta-block, round, or restart after this instant,
    /// and return the best valid stream so far. Work already started is
    /// finished first. Output under a deadline depends on timing, so it is
    /// deterministic only without one.
    pub deadline: Option<Instant>,
    /// When set (for example from an interrupt handler), stop as if the
    /// deadline had passed.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Heap memory budget in bytes of the whole run (`None`: no limit, the
    /// built-in defaults). Every structure whose size depends on the input
    /// is charged before it is allocated; what does not fit is reduced or
    /// skipped (fewer labels per position, the match finder per parse
    /// instead of a kept table, fewer entropy threads, a meta-block or the
    /// structure stage left as it is). See [`crate::memory_need`] for the
    /// budget at which nothing is reduced, and [`crate::MEMORY_SLACK`].
    pub memory_bytes: Option<usize>,
    /// Run only the tier of the effort level, not the lower tiers first. The
    /// result is then not guaranteed to be no larger than a lower level's.
    pub single_tier: bool,
    /// The static dictionary index to use: [`crate::dict::DictIndex::for_data`]
    /// of this data gives the same matches as the default (the shared full
    /// index) and is much cheaper to build for small inputs.
    pub dict: Option<Arc<crate::dict::DictIndex>>,
    /// Match tables shared with other calls on the same data (for example the
    /// screening and full effort runs of the command line tool): each table
    /// is built once while the cache holds it. Ignored under a memory budget
    /// (`memory_bytes`). The output does not depend on it.
    pub match_tables: Option<Arc<crate::parse::MatchTableCache>>,
    /// Most worker threads one call may use (0: the available parallelism,
    /// at most 8). The output does not depend on this value.
    pub threads: u32,
}

/// The result of [`crate::optimize_stream_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Optimized {
    /// The best stream found; it decodes to the data and is never larger
    /// than the input stream.
    pub stream: Stream,
    /// Whether the deadline or the cancel flag cut the work short.
    pub stopped: bool,
}

/// Exact serialized size of a meta-block before and after an optimizer ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    /// Exact bits before the optimizer ran.
    pub bits_before: u64,
    /// Exact bits after the optimizer ran. Never larger than `bits_before`.
    pub bits_after: u64,
}

/// Errors returned by the optimizers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The core crate rejected a meta-block or stream.
    Core(krapfli::Error),
    /// The match finder failed.
    MatchFinder(krapfli_lz::Error),
    /// An allocation sized from the input failed.
    AllocationFailed,
    /// An internal invariant did not hold. This is a bug, reported instead of panicking.
    InvariantViolated(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::MatchFinder(e) => write!(f, "match finder error: {e}"),
            Self::AllocationFailed => f.write_str("allocation failed"),
            Self::InvariantViolated(what) => write!(f, "internal invariant violated: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<krapfli::Error> for Error {
    fn from(e: krapfli::Error) -> Self {
        Self::Core(e)
    }
}

impl From<krapfli_lz::Error> for Error {
    fn from(e: krapfli_lz::Error) -> Self {
        Self::MatchFinder(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_names_each_variant() {
        let core = Error::from(krapfli::Error::Truncated);
        assert_eq!(core, Error::Core(krapfli::Error::Truncated));
        assert_eq!(
            core.to_string(),
            format!("core error: {}", krapfli::Error::Truncated)
        );
        let lz = Error::from(krapfli_lz::Error::OutOfRange);
        assert_eq!(lz, Error::MatchFinder(krapfli_lz::Error::OutOfRange));
        assert_eq!(
            lz.to_string(),
            format!("match finder error: {}", krapfli_lz::Error::OutOfRange)
        );
        assert_eq!(Error::AllocationFailed.to_string(), "allocation failed");
        assert_eq!(
            Error::InvariantViolated("x").to_string(),
            "internal invariant violated: x"
        );
    }

    #[test]
    fn effort_default_is_level_ten_seed_zero() {
        assert_eq!(Effort::default(), Effort { level: 10, seed: 0 });
    }
}
