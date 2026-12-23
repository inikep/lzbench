// SPDX-License-Identifier: MIT
//! Searching meta-block boundaries: greedy merging of adjacent meta-blocks
//! and recursive splitting, every decision taken on exact serialized bits.
//!
//! Candidates are first built by [`super::surgery`] (which carries the entropy
//! structure over, so a candidate costs about what its parts did) and then
//! improved by a cheap (level 1) entropy optimization; a candidate is taken
//! only if that already beats the original. The full-effort re-parse and
//! entropy optimization are left to the caller for the blocks that changed
//! (marked `dirty`).

use super::surgery::{merge, split};
use crate::checked;
use crate::entropy::{exact_bits, optimize_entropy};
use crate::parse::meta_block_len;
use crate::types::{Effort, Error};
use krapfli::MetaBlockEnv;
use krapfli::ir::{CompressedMetaBlock, MetaBlock};
use krapfli::tables::MAX_META_BLOCK_LEN;

/// One meta-block of the stream being restructured.
#[derive(Debug, Clone)]
pub(super) struct Item {
    /// The meta-block.
    pub(super) block: MetaBlock,
    /// Output offset where it starts.
    pub(super) start: usize,
    /// Number of output bytes.
    pub(super) len: usize,
    /// True when the block changed and its parse should be re-optimized.
    pub(super) dirty: bool,
    /// Distance caches before and after the block as it was in the input
    /// stream (`None` once the block changed).
    pub(super) caches: Option<([u32; 4], [u32; 4])>,
}

/// How much boundary search to do; see [`Plan::for_effort`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Plan {
    /// Try merging adjacent compressed meta-blocks.
    pub(super) merge: bool,
    /// Evenly spaced split positions priced per meta-block.
    pub(super) split_candidates: usize,
    /// Best-priced split positions that are entropy-optimized and compared.
    pub(super) split_top: usize,
    /// Levels of recursive splitting.
    pub(super) split_depth: u32,
    /// Halving steps of local search around the best cut.
    pub(super) refine_steps: u32,
    /// Meta-blocks shorter than this many bytes are not split.
    pub(super) min_split_len: usize,
}

impl Plan {
    /// The plan for an effort level.
    pub(super) fn for_effort(effort: &Effort) -> Self {
        let (split_candidates, split_top, split_depth, refine_steps) = match effort.level {
            0..=1 => (3, 1, 1, 0),
            2..=10 => (7, 2, 2, 2),
            11..=100 => (15, 3, 3, 3),
            _ => (31, 4, 4, 4),
        };
        Self {
            merge: true,
            split_candidates,
            split_top,
            split_depth,
            refine_steps,
            min_split_len: 4096,
        }
    }
}

/// Fixed inputs of the search.
#[derive(Clone, Copy)]
pub(super) struct Ctx<'a> {
    /// The decoded stream output.
    pub(super) data: &'a [u8],
    /// Window size exponent of the stream.
    pub(super) window_bits: u8,
    /// Effort of the entropy optimizer when it scores candidates. Accepted
    /// candidates are re-optimized at the full effort afterwards.
    pub(super) screen: Effort,
    /// Search settings.
    pub(super) plan: Plan,
}

impl<'a> Ctx<'a> {
    fn env(&self, start: usize) -> MetaBlockEnv<'a> {
        MetaBlockEnv {
            data: self.data,
            start,
            window_bits: self.window_bits,
        }
    }

    fn bits(&self, mb: &CompressedMetaBlock, start: usize) -> Result<u64, Error> {
        exact_bits(mb, &self.env(start))
    }

    /// Entropy-optimizes `mb` at `start` with the screening effort; returns
    /// its exact bits.
    fn polish(&self, mb: &mut CompressedMetaBlock, start: usize) -> Result<u64, Error> {
        let out = optimize_entropy(mb, &self.env(start), &self.screen)?;
        Ok(out.bits_after)
    }
}

/// Greedily merges each compressed meta-block into the one before it when
/// the merged, entropy-optimized block is smaller than the two apart.
pub(super) fn merge_pass(items: Vec<Item>, ctx: &Ctx<'_>) -> Result<Vec<Item>, Error> {
    let mut out: Vec<Item> = checked::with_capacity(items.len());
    for item in items {
        if let Some(last) = out.last_mut()
            && try_merge(last, &item, ctx)?
        {
            continue;
        }
        out.push(item);
    }
    Ok(out)
}

/// Merges `next` into `last` if that lowers the exact cost.
fn try_merge(last: &mut Item, next: &Item, ctx: &Ctx<'_>) -> Result<bool, Error> {
    let (MetaBlock::Compressed(a), MetaBlock::Compressed(b)) = (&last.block, &next.block) else {
        return Ok(false);
    };
    let total = last.len.saturating_add(next.len);
    if u64::try_from(total).map_or(true, |t| t > u64::from(MAX_META_BLOCK_LEN)) {
        return Ok(false);
    }
    let Some(mut cand) = merge(a, b) else {
        return Ok(false);
    };
    let apart = ctx
        .bits(a, last.start)?
        .saturating_add(ctx.bits(b, next.start)?);
    let merged = ctx.polish(&mut cand, last.start)?;
    if merged >= apart {
        return Ok(false);
    }
    last.block = MetaBlock::Compressed(Box::new(cand));
    last.len = total;
    last.dirty = true;
    last.caches = None;
    Ok(true)
}

/// Recursively splits every compressed meta-block where two meta-blocks are
/// cheaper than one.
pub(super) fn split_pass(items: Vec<Item>, ctx: &Ctx<'_>) -> Result<Vec<Item>, Error> {
    let mut out = checked::with_capacity(items.len());
    for item in items {
        split_rec(item, ctx, ctx.plan.split_depth, &mut out)?;
    }
    Ok(out)
}

/// Splits `item` (up to `depth` levels) and appends the pieces to `out`.
fn split_rec(item: Item, ctx: &Ctx<'_>, depth: u32, out: &mut Vec<Item>) -> Result<(), Error> {
    let best = match &item.block {
        MetaBlock::Compressed(mb) if depth > 0 && item.len >= ctx.plan.min_split_len => {
            best_split(mb, item.start, ctx)?
        }
        _ => None,
    };
    if let Some((left, right)) = best {
        let next = depth.saturating_sub(1);
        split_rec(left, ctx, next, out)?;
        split_rec(right, ctx, next, out)
    } else {
        out.push(item);
        Ok(())
    }
}

/// A priced split: the cut command, the two halves, and their exact bits.
struct Cut {
    at: usize,
    bits: u64,
    left: CompressedMetaBlock,
    right: CompressedMetaBlock,
    left_len: usize,
}

/// The best split of `mb` if it beats `mb`; else `None`.
fn best_split(
    mb: &CompressedMetaBlock,
    start: usize,
    ctx: &Ctx<'_>,
) -> Result<Option<(Item, Item)>, Error> {
    let whole = ctx.bits(mb, start)?;
    let len = meta_block_len(mb, &ctx.env(start))?;
    // Only the best `split_top` cuts are kept (in the order a stable sort by
    // price gives), so memory holds at most that many splits plus one.
    let top = ctx.plan.split_top.max(1);
    let mut cuts: Vec<Cut> = Vec::new();
    let mut ats = candidate_cuts(mb, ctx.plan.split_candidates);
    ats.extend(super::cuts::boundary_cuts(mb, ctx.plan.split_candidates));
    ats.sort_unstable();
    ats.dedup();
    for at in ats {
        if let Some(cut) = price_cut(mb, at, start, ctx)? {
            let slot = cuts.partition_point(|c| c.bits <= cut.bits);
            if slot < top {
                checked::insert(&mut cuts, slot, cut)?;
                cuts.truncate(top);
            }
        }
    }
    let mut best: Option<Cut> = None;
    for mut cut in cuts {
        polish_cut(&mut cut, start, ctx)?;
        if cut.bits < whole && best.as_ref().is_none_or(|b| cut.bits < b.bits) {
            best = Some(cut);
        }
    }
    let best = match best {
        Some(cut) => refine(mb, start, ctx, cut)?,
        None => return Ok(None),
    };
    let item = |mb: CompressedMetaBlock, start, len| Item {
        block: MetaBlock::Compressed(Box::new(mb)),
        start,
        len,
        dirty: true,
        caches: None,
    };
    let right_len = len.saturating_sub(best.left_len);
    let right_start = start.saturating_add(best.left_len);
    Ok(Some((
        item(best.left, start, best.left_len),
        item(best.right, right_start, right_len),
    )))
}

/// Entropy-optimizes both halves of `cut` and updates its bits.
fn polish_cut(cut: &mut Cut, start: usize, ctx: &Ctx<'_>) -> Result<(), Error> {
    let right_start = start.saturating_add(cut.left_len);
    cut.bits = ctx
        .polish(&mut cut.left, start)?
        .saturating_add(ctx.polish(&mut cut.right, right_start)?);
    Ok(())
}

/// Moves the cut of `best` by halving steps while that lowers the cost.
fn refine(mb: &CompressedMetaBlock, start: usize, ctx: &Ctx<'_>, best: Cut) -> Result<Cut, Error> {
    let mut best = best;
    let parts = ctx.plan.split_candidates.saturating_add(1);
    let mut step = mb.commands.len().checked_div(parts).unwrap_or(0);
    for _ in 0..ctx.plan.refine_steps {
        step /= 2;
        if step == 0 {
            break;
        }
        let around = [best.at.saturating_sub(step), best.at.saturating_add(step)];
        for at in around {
            let Some(mut cut) = price_cut(mb, at, start, ctx)? else {
                continue;
            };
            polish_cut(&mut cut, start, ctx)?;
            if cut.bits < best.bits {
                best = cut;
            }
        }
    }
    Ok(best)
}

/// Splits `mb` before command `at` and prices the halves as they are.
fn price_cut(
    mb: &CompressedMetaBlock,
    at: usize,
    start: usize,
    ctx: &Ctx<'_>,
) -> Result<Option<Cut>, Error> {
    let Some((left, right, left_len)) = split(mb, at, &ctx.env(start)) else {
        return Ok(None);
    };
    let bits = ctx
        .bits(&left, start)?
        .saturating_add(ctx.bits(&right, start.saturating_add(left_len))?);
    Ok(Some(Cut {
        at,
        bits,
        left,
        right,
        left_len,
    }))
}

/// Command indices that cut `mb` into `count + 1` parts of about equal
/// nominal output length (deduplicated, each in `1..commands.len()`).
pub(super) fn candidate_cuts(mb: &CompressedMetaBlock, count: usize) -> Vec<usize> {
    let total = mb.nominal_len();
    let parts = u64::try_from(count).unwrap_or(u64::MAX).saturating_add(1);
    let mut targets = (1..parts).map(|k| {
        let num = u128::from(total).saturating_mul(u128::from(k));
        u64::try_from(num.checked_div(u128::from(parts)).unwrap_or(0)).unwrap_or(u64::MAX)
    });
    let mut out = Vec::new();
    let mut pos = 0u64;
    let mut target = targets.next();
    for (i, c) in mb.commands.iter().enumerate() {
        while let Some(t) = target
            && pos >= t
        {
            if i > 0 && out.last() != Some(&i) {
                out.push(i);
            }
            target = targets.next();
        }
        pos = pos
            .saturating_add(u64::from(c.insert_len))
            .saturating_add(u64::from(c.copy_len));
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
mod tests {
    use super::*;
    use krapfli::ir::{BlockSplit, Command, ContextMode, DistSymbol, DistanceParams};

    fn block(n: usize) -> CompressedMetaBlock {
        let cmd = Command {
            insert_len: 1,
            copy_len: 3,
            distance: 1,
            dist_symbol: DistSymbol::Explicit,
        };
        let count = u32::try_from(n).unwrap();
        CompressedMetaBlock {
            commands: vec![cmd; n],
            literals: vec![b'a'; n],
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(count),
            command_split: BlockSplit::single(count),
            distance_split: BlockSplit::single(count),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        }
    }

    #[test]
    fn cuts_are_even_and_in_range() {
        assert_eq!(candidate_cuts(&block(8), 3), vec![2, 4, 6]);
        assert_eq!(candidate_cuts(&block(2), 7), vec![1]);
        assert_eq!(candidate_cuts(&block(1), 3), Vec::<usize>::new());
    }

    #[test]
    fn plans_grow_with_effort() {
        let p1 = Plan::for_effort(&Effort { level: 1, seed: 0 });
        let p10 = Plan::for_effort(&Effort::default());
        assert!(p1.split_candidates < p10.split_candidates);
        assert!(p1.split_depth <= p10.split_depth);
    }
}

#[cfg(test)]
#[path = "search_tests.rs"]
mod pass_tests;
