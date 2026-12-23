// SPDX-License-Identifier: MIT
//! Meta-block structure optimization.
//!
//! The reference encoder ends meta-blocks only on size limits, never by
//! cost. This stage revisits the boundaries of an optimized stream:
//!
//! - adjacent compressed meta-blocks are merged greedily when one meta-block
//!   (sharing prefix codes and headers) is cheaper than two;
//! - each compressed meta-block is split recursively when two meta-blocks
//!   (each with its own codes, context maps, and distance parameters) are
//!   cheaper than one;
//! - the window size is lowered to 16 bits (the cheapest header) when the
//!   stream still decodes to the same bytes with it.
//!
//! Candidates are built by [`surgery`] and scored by the entropy optimizer
//! and exact serialized bits; blocks that changed are then re-parsed and
//! re-optimized by the normal per-block pipeline, with the distance cache
//! chained across all meta-blocks. Every step is deterministic, and the
//! caller keeps the result only if the whole stream got smaller.

mod cuts;
mod pieces;
mod runs;
mod search;
pub mod surgery;
mod window;

use crate::budget::Budget;
use crate::checked;
use crate::parse::{DictMatcher, end_cache, rebase_start_cache};
use crate::pipeline::{Ctx as BlockCtx, optimize_block, optimize_stream_with, smaller};
use crate::types::{Effort, Error};
use krapfli::ir::{MetaBlock, Stream};
use krapfli::{Limits, MetaBlockEnv};
pub(crate) use pieces::split_pieces;
use search::{Ctx, Item, Plan};

/// Which stages [`optimize`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stages {
    /// Run the meta-block structure stage (merging, splitting, window).
    pub structure: bool,
    /// At effort levels above 1, first run the lower tiers (level 1 and the
    /// other presets below the level), each from the previous result, so a
    /// higher level is never larger than level 1 or any lower preset.
    /// Without it only the tier of the level runs.
    pub level_one_guard: bool,
}

impl Default for Stages {
    fn default() -> Self {
        Self {
            structure: true,
            level_one_guard: true,
        }
    }
}

/// [`crate::optimize_stream`] with a choice of stages.
///
/// # Errors
/// As [`crate::optimize_stream`].
pub fn optimize(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    stages: Stages,
) -> Result<Stream, Error> {
    optimize_stream_with(stream, data, effort, stages)
}

/// Restructures the meta-blocks of `stream`, which must decode to `data`.
/// The result decodes to `data`; the caller compares sizes.
///
/// # Errors
/// Core errors for an invalid stream, or [`Error::InvariantViolated`] if the
/// result does not decode to `data` (a bug).
pub fn restructure(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    dict: &dyn DictMatcher,
) -> Result<Stream, Error> {
    let budget = Budget::unlimited();
    let ctx = BlockCtx {
        dict,
        budget: &budget,
    };
    restructure_with(stream, data, effort, effort, &ctx)
}

/// [`restructure`] searching with the plan of `plan_effort` and re-optimizing
/// changed meta-blocks at `effort`, under the limits of `block_ctx`.
pub(crate) fn restructure_with(
    stream: &Stream,
    data: &[u8],
    plan_effort: &Effort,
    effort: &Effort,
    block_ctx: &BlockCtx<'_>,
) -> Result<Stream, Error> {
    let (_, traces) = krapfli::interpret::execute(stream, &Limits::unlimited())?;
    let items: Vec<Item> = stream
        .meta_blocks
        .iter()
        .zip(&traces)
        .map(|(block, t)| Item {
            block: block.clone(),
            start: t.start,
            len: t.end.saturating_sub(t.start),
            dirty: false,
            caches: Some((t.cache_before.0, t.cache_after.0)),
        })
        .collect();
    let ctx = Ctx {
        data,
        window_bits: stream.window_bits,
        screen: Effort {
            level: 1,
            seed: effort.seed,
        },
        plan: Plan::for_effort(plan_effort),
    };
    let items = if ctx.plan.merge {
        search::merge_pass(items, &ctx)?
    } else {
        items
    };
    let items = search::split_pass(items, &ctx)?;
    let mut out = finalize(items, &ctx, effort, block_ctx)?;
    if let Some(lowered) = window::lower(&out, data) {
        out = smaller(out, lowered)?;
    }
    let decoded = krapfli::interpret(&out, &Limits::unlimited())?;
    if decoded != data {
        return Err(Error::InvariantViolated(
            "restructured stream does not decode to the data",
        ));
    }
    Ok(out)
}

/// `stream` with the cheapest window header (16 bits) if that is not yet
/// used and still decodes to `data`.
pub(crate) fn lower_window(stream: &Stream, data: &[u8]) -> Option<Stream> {
    window::lower(stream, data)
}

/// Re-optimizes the changed meta-blocks and repairs the short distance
/// codes of the others, chaining the distance cache through the stream.
fn finalize(
    items: Vec<Item>,
    ctx: &Ctx<'_>,
    effort: &Effort,
    block_ctx: &BlockCtx<'_>,
) -> Result<Stream, Error> {
    let mut cache = krapfli::distance::DistanceCache::default().0;
    let mut meta_blocks = checked::with_capacity(items.len());
    for mut item in items {
        if let MetaBlock::Compressed(mb) = &mut item.block {
            let env = MetaBlockEnv {
                data: ctx.data,
                start: item.start,
                window_bits: ctx.window_bits,
            };
            cache = match item.caches {
                _ if item.dirty => optimize_block(mb, &env, effort, cache, block_ctx)?,
                Some((before, after)) if before == cache => after,
                _ => {
                    rebase_start_cache(mb, &env, cache)?;
                    end_cache(mb, &env, cache)?
                }
            };
        }
        meta_blocks.push(item.block);
    }
    Ok(Stream {
        window_bits: ctx.window_bits,
        meta_blocks,
    })
}

#[cfg(test)]
#[path = "finalize_tests.rs"]
mod finalize_tests;
