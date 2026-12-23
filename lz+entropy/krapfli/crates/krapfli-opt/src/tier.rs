// SPDX-License-Identifier: MIT
//! Effort tiers: the work each band of effort levels does, and the chain of
//! tiers a run goes through.
//!
//! Levels are grouped into five tiers (1, 2 to 5, 6 to 10, 11 to 100, and
//! above 100). A run at some level optimizes with the top preset of every
//! lower tier in turn, each starting from the previous result, and ends with
//! the requested level itself. Since no stage ever returns a stream larger
//! than its input, a higher tier is never larger than a lower one on the same
//! input, and the work of the lower tiers is a good starting point.

use crate::types::Effort;

/// The work of one tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tier {
    /// Effort level whose [`crate::parse::ParseConfig`] the parser uses.
    pub(crate) parse_level: u32,
    /// Effort level of the entropy stage inside the per-block loop.
    pub(crate) entropy_level: u32,
    /// Parse and entropy rounds per meta-block (the loop also stops at the
    /// first round without an exact gain).
    pub(crate) rounds: u32,
    /// Restarts per meta-block. The first one is a code-length kick (see
    /// [`crate::pipeline`]) when `kick` is set, the others perturbation
    /// restarts.
    pub(crate) restarts: u32,
    /// Whether the first restart re-parses under the code lengths of the
    /// converged statistics instead of perturbed costs.
    pub(crate) kick: bool,
    /// Effort level of the meta-block structure stage, if it runs.
    pub(crate) structure: Option<u32>,
    /// Minimum explicit match lengths of the basin restarts per meta-block
    /// (see [`crate::pipeline`]), tried after the other restarts.
    pub(crate) basins: &'static [u32],
    /// Piece counts of the non-greedy meta-block split stage
    /// ([`crate::meta::split_pieces`]); empty when it does not run.
    pub(crate) pieces: &'static [usize],
}

/// The top level of each tier below the last, in increasing order: the
/// levels a longer chain passes through.
const PRESETS: [u32; 4] = [1, 5, 10, 100];

/// The tier of `level` (level 0 does no work and is not mapped here).
///
/// Measured on the dev sample (CPU as a multiple of stock quality 11, files
/// over 100 KB): the structure stage at level 1 cost 0.3 to 1.4 times
/// quality 11 for at most one byte per file, so it starts at the third tier.
/// Mid tier (2 to 5): one restart per meta-block. Two restarts gained 0.05
/// points of median for about 40% more CPU. Third tier: one round at the
/// level-10 parse settings; a second round cost about 7 times quality 11 more
/// for 0.006 points of median.
///
/// Effort 10 recipe (E-006, 27 dev files, CPU of the effort-10 run): the
/// code-length kick as its restart cost 17% more CPU than a perturbation
/// restart for 0.008% of bytes, so it starts at the fourth tier. The
/// K-piece split stage ([`crate::meta::split_pieces`]) gained 0.025%
/// (`kennedy.xls` 1.4% smaller, no other file) but its statistics screen
/// passed many mid-size files that it then did not shrink (60% to 80% more
/// CPU on minified JavaScript and CSS), so it starts at the fourth tier as
/// well. Basin restarts at minimum match
/// lengths 8 and 4 gained 0.053% (9 of 27 files, `world-atlas` 2.3%) for 48%
/// more CPU, and one at length 8 in place of the kick 0.026% for 46%, so they
/// start at the fourth tier too.
pub(crate) fn of(level: u32) -> Tier {
    match level {
        0..=1 => Tier {
            parse_level: 1,
            entropy_level: 1,
            rounds: 1,
            restarts: 0,
            kick: false,
            structure: None,
            basins: &[],
            pieces: &[],
        },
        2..=5 => Tier {
            parse_level: 1,
            entropy_level: 1,
            rounds: 1,
            restarts: 1,
            kick: true,
            structure: None,
            basins: &[],
            pieces: &[],
        },
        6..=10 => Tier {
            parse_level: 10,
            entropy_level: 10,
            rounds: 1,
            restarts: 1,
            kick: false,
            structure: Some(10),
            basins: &[],
            pieces: &[],
        },
        11..=100 => Tier {
            parse_level: 100,
            entropy_level: 100,
            rounds: 4,
            restarts: 2,
            kick: true,
            structure: Some(100),
            basins: &[8, 4],
            pieces: &[4, 8],
        },
        _ => Tier {
            parse_level: level,
            entropy_level: level,
            rounds: 8,
            restarts: 4,
            kick: true,
            structure: Some(level),
            basins: &[8, 4],
            pieces: &[4, 8],
        },
    }
}

/// The levels a run at `level` goes through, in order: every preset below
/// the tier of `level` that is above `completed` (the level the input was
/// already optimized at, 0 for none), then `level` itself. Empty when
/// `level` is not above `completed`, or is 0.
pub(crate) fn chain(level: u32, completed: u32) -> Vec<u32> {
    if level == 0 || level <= completed {
        return Vec::new();
    }
    let tier = of(level);
    let mut out: Vec<u32> = PRESETS
        .iter()
        .copied()
        .filter(|&p| p > completed && p < level && of(p) != tier)
        .collect();
    out.push(level);
    out
}

/// `effort` with its level replaced.
pub(crate) fn at(effort: &Effort, level: u32) -> Effort {
    Effort {
        level,
        seed: effort.seed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_pass_through_lower_presets() {
        assert_eq!(chain(0, 0), Vec::<u32>::new());
        assert_eq!(chain(1, 0), [1]);
        assert_eq!(chain(1, 1), Vec::<u32>::new());
        assert_eq!(chain(3, 0), [1, 3]);
        assert_eq!(chain(5, 0), [1, 5]);
        assert_eq!(chain(10, 0), [1, 5, 10]);
        assert_eq!(chain(10, 1), [5, 10]);
        assert_eq!(chain(7, 0), [1, 5, 7]);
        assert_eq!(chain(100, 0), [1, 5, 10, 100]);
        assert_eq!(chain(1000, 5), [10, 100, 1000]);
    }

    #[test]
    fn levels_in_one_tier_do_the_same_work() {
        assert_eq!(of(2), of(5));
        assert_eq!(of(6), of(10));
        assert_eq!(of(11), of(100));
        assert_ne!(of(1), of(5));
        assert_ne!(of(5), of(10));
    }

    #[test]
    fn expensive_stages_start_where_measured() {
        // Up to effort 10: no K-piece splits and no basin restarts; effort
        // 10 restarts by perturbation.
        assert!(!of(10).kick);
        for level in [1, 5, 10] {
            assert!(of(level).pieces.is_empty() && of(level).basins.is_empty());
        }
        // From effort 11: the kick and both basin restarts.
        for level in [11, 100, 1000] {
            assert!(of(level).kick);
            assert_eq!(of(level).basins, [8, 4]);
            assert_eq!(of(level).pieces, [4, 8]);
        }
    }
}
