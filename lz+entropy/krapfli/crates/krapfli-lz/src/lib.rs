// SPDX-License-Identifier: MIT
//! Exhaustive LZ77 match finder for krapfli.
//!
//! For every input position this crate reports the **Pareto frontier** of backward
//! matches: the matches that are not dominated by a match that is both at least as
//! long and at least as close.
//!
//! # Semantics
//!
//! For input `data`, position `i`, and window `D(i) = min(i, max_distance)`, a match
//! is a pair `(len, dist)` with `1 <= dist <= D(i)`, `2 <= len`, `i + len <= data.len()`,
//! `len <= max_len`, and `data[i..i + len] == data[i - dist..i - dist + len]` (overlap
//! allowed, which is LZ77 copy semantics). The exact frontier at `i` lists, for every
//! length `L` in `min_len..=longest`, the smallest distance that achieves a length of at
//! least `L`, merged into entries `(len, dist)` where `len` is the longest match at that
//! distance (capped at `max_len` and at the end of the data). Entries have strictly
//! increasing `len` and strictly increasing `dist`.
//!
//! # Algorithm
//!
//! A binary-tree match finder in the style of LZMA's `bt` finders, with one tree per
//! two-byte prefix (65,536 directly indexed roots, so lengths 2 and 3 are found by the
//! same exact search and no hashing is involved). See the `search` module docs for the
//! invariants. Comparisons start from proven lower bounds carried over from the
//! previous position, which keeps runs and long repeats cheap.
//!
//! # Exactness per mode
//!
//! * Exact (`depth: None, nice_len: None`): the exact frontier at every position.
//! * Nice (`depth: None, nice_len: Some(k)`): with `K = min(k, max_len)`, the prefix of
//!   the exact frontier up to and including its first entry of length `>= K`. That
//!   entry carries its true length (it is extended past `K`). Only entries longer than
//!   it are lost.
//! * Bounded (`depth: Some(_)`): every entry is a real match and the list has the
//!   frontier shape, but entries can be missing or shorter.
//!
//! # Cost
//!
//! Memory is about 8 bytes per byte of `min(data.len(), max_distance + 1)` plus 256 KiB,
//! plus the caller's output. Time per position is the length of the tree search path
//! (bounded by `depth`) plus the bytes compared beyond the carried lower bounds
//! (bounded by `nice_len`). All-zero and periodic inputs cost O(1) per position in
//! every mode. Exact mode has no worst-case bound: adversarial inputs can make search
//! paths long, which is what `depth` is for.
//!
//! # Example
//!
//! ```
//! use krapfli_lz::{Config, Match, MatchFinder};
//!
//! let data = b"abcabcabcd";
//! let mut finder = MatchFinder::new(data, Config::exact())?;
//! finder.skip(3)?;
//! let mut out = Vec::new();
//! finder.next_matches(&mut out)?;
//! assert_eq!(out, [Match { len: 6, dist: 3 }]);
//! # Ok::<(), krapfli_lz::Error>(())
//! ```

#![forbid(unsafe_code)]

mod checked;
mod compare;
mod config;
mod error;
mod finder;
mod search;
mod table;
mod tree;
mod window;

pub use compare::longest_match_at_distance;
pub use config::{Config, DEFAULT_MAX_LEN, MAX_DISTANCE, MIN_MATCH_LEN};
pub use error::Error;
pub use finder::MatchFinder;
pub use table::MatchTable;
pub use window::MatchWindow;

/// One backward match: copy `len` bytes from `dist` bytes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Match {
    /// Match length, `>= 2`.
    pub len: u32,
    /// Backward distance, `>= 1`.
    pub dist: u32,
}
