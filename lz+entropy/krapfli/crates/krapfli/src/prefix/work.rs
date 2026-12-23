// SPDX-License-Identifier: MIT
//! Deterministic work accounting for the header-aware code search.
//!
//! The search counts abstract work units (roughly one per code length
//! or context map value visited, see [`crate::prefix::optimize`]) instead of measuring time, so a
//! budget changes how far the search goes but never makes the output depend
//! on the machine or its load.

/// A budget of work units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Work {
    left: u64,
    spent: u64,
}

impl Work {
    /// A budget of `limit` units.
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            left: limit,
            spent: 0,
        }
    }

    /// A budget that never runs out.
    pub(crate) fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// Spends `units`; returns false once the budget is used up (the
    /// remaining units are spent then).
    pub(crate) fn charge(&mut self, units: u64) -> bool {
        let take = units.min(self.left);
        self.left = self.left.saturating_sub(take);
        self.spent = self.spent.saturating_add(take);
        take == units
    }

    /// True when no unit is left.
    pub(crate) fn exhausted(&self) -> bool {
        self.left == 0
    }

    /// Units spent so far.
    #[cfg(test)]
    pub(crate) fn spent(&self) -> u64 {
        self.spent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charges_until_exhausted() {
        let mut w = Work::new(10);
        assert!(w.charge(4));
        assert!(!w.exhausted());
        assert!(!w.charge(7));
        assert!(w.exhausted());
        assert_eq!(w.spent(), 10);
        assert!(!w.charge(1));
        let mut u = Work::unlimited();
        assert!(u.charge(u64::MAX / 2));
        assert!(!u.exhausted());
    }
}
