// SPDX-License-Identifier: MIT
//! Where the parser reads match frontiers: a prebuilt table covering the
//! meta-block, or a sliding window built segment by segment.

use crate::types::Error;
use core::ops::Range;
use krapfli_lz::{Match, MatchTable, MatchWindow};

/// Match frontiers by absolute position.
pub(super) enum Frontiers<'a> {
    /// A table covering every position the parser asks for.
    Table(&'a MatchTable),
    /// A window moved forward to each segment.
    Window(Box<MatchWindow<'a>>),
}

impl Frontiers<'_> {
    /// Makes the frontiers of the absolute positions `range` available.
    pub(super) fn prepare(&mut self, range: Range<usize>) -> Result<(), Error> {
        match self {
            Self::Table(_) => Ok(()),
            Self::Window(w) => Ok(w.slide(range)?),
        }
    }

    /// The frontier of absolute position `pos` (empty if unavailable).
    pub(super) fn get(&self, pos: usize) -> &[Match] {
        match self {
            Self::Table(t) => t.get(pos),
            Self::Window(w) => w.get(pos),
        }
    }
}
