// SPDX-License-Identifier: MIT
//! The krapfli compression pipeline, without the command line around it.
//!
//! [`seeds`] plans and produces the baseline streams, [`window`] derives some
//! of them without another encoder run, and [`pipeline`] optimizes them,
//! decodes every candidate, compares it with the input, and keeps the
//! smallest. The `krapfli` command and the C interface both call this crate,
//! so they write the same bytes. It does no file or terminal input or output.
#![forbid(unsafe_code)]

// `cref` implies `seed`, so every gate names `seed` alone. With `cref` the
// seeds come from the C encoder and krapfli-seed is linked but unused.
#[cfg(feature = "cref")]
use krapfli_seed as _;

pub mod pipeline;
pub mod seeds;
pub mod window;

use std::fmt;

/// Why the pipeline produced no stream. Neither happens in normal use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    /// No candidate survived verification.
    NoCandidate,
    /// A worker thread could not be started or panicked.
    Worker(&'static str),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCandidate => f.write_str("no candidate stream passed verification"),
            Self::Worker(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for EncodeError {}

#[cfg(test)]
mod tests {
    use super::EncodeError;

    #[test]
    fn errors_say_what_failed() {
        assert_eq!(
            EncodeError::NoCandidate.to_string(),
            "no candidate stream passed verification"
        );
        assert_eq!(EncodeError::Worker("it broke").to_string(), "it broke");
    }
}
