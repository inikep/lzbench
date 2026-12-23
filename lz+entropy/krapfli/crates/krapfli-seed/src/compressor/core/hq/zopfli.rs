// SPDX-License-Identifier: MIT
//! The dynamic program that chooses qualities ten and eleven's commands.
//!
//! Ports `c/enc/backward_references_hq.c` from the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! The greedy encoder decides one command at a time and never reconsiders. This
//! one prices every command that could start at every position and then takes
//! the cheapest path through the whole block. Three things make that tractable:
//! only the eight cheapest command starts are ever expanded, a copy shorter
//! than one already known to reach a position is skipped outright, and a very
//! long copy lets the search stride past the positions it covers.
//!
//! Every comparison below is a strict `<` on an `f32`, so the arithmetic in
//! [`super::cost`] is as much a part of the output as the decisions here are.

use alloc::vec::Vec;

use crate::simd::Simd;

use self::path::{
    BlockRef, DpState, UpdateContext, compute_shortest_path_from_nodes, create_commands,
    evaluate_node,
};
use self::pricing::update_nodes;
use self::search::{MatchSearch, collect_all_matches};
use super::cost::ZopfliCostModel;
use super::h10::{BackwardMatch, BinaryTreeMatcher, HASH_TYPE_LENGTH};
use super::literal_cost::RingSpan;
use super::nodes::{StartPosQueue, ZopfliNode};
use super::params::HqParams;
use crate::cast::u32_to_usize;
use crate::compressor::core::rfc9841::context::SharedContextInner;
use crate::ix::{at, sub, tail};
use crate::shared::command::Command;

mod path;
mod pricing;
mod probe;
mod search;

pub(crate) use probe::ProbeMemo;

/// Copy length past which the search strides rather than examining every byte
/// (`BROTLI_LONG_COPY_QUICK_STEP`).
const LONG_COPY_QUICK_STEP: usize = 16_384;

/// The block a Zopfli pass runs over and what it runs with.
#[derive(Clone, Copy)]
pub(crate) struct ZopfliBlock<'a> {
    /// The block's bytes: `span.len` of them from `span.pos` in the ring.
    pub(crate) span: RingSpan<'a>,
    pub(crate) params: &'a HqParams,
    /// The attached prefix dictionary, if any.
    pub(crate) attached: Option<&'a SharedContextInner>,
}

/// Where a Zopfli pass leaves its result.
pub(crate) struct ZopfliOutput<'a> {
    pub(crate) state: &'a mut ZopfliState,
    /// The commands are appended here.
    pub(crate) commands: &'a mut Vec<Command>,
}

/// The mutable encoder state a Zopfli pass consumes and updates.
pub(crate) struct ZopfliState {
    /// The four distances that have short codes.
    pub(crate) dist_cache: [i32; 4],
    /// Literals produced but not yet attached to a command.
    pub(crate) last_insert_len: usize,
    /// Literals in the commands emitted for the current meta-block.
    pub(crate) num_literals: usize,
}

impl Default for ZopfliState {
    /// Returns the state a fresh stream starts from.
    fn default() -> Self {
        Self {
            dist_cache: [4, 11, 15, 16],
            last_insert_len: 0,
            num_literals: 0,
        }
    }
}

/// Reusable storage for one stream's worth of Zopfli passes.
///
/// Allocated once and grown only when a larger block arrives, so no position
/// and no dynamic-programming edge ever allocates.
pub(crate) struct ZopfliWorkspace {
    nodes: Vec<ZopfliNode>,
    queue: StartPosQueue,
    /// Matches at the position being examined, for quality ten.
    scratch: Vec<BackwardMatch>,
    /// Every position's matches end to end, for quality eleven.
    arena: Vec<BackwardMatch>,
    /// How many of [`ZopfliWorkspace::arena`] belong to each position.
    num_matches: Vec<u32>,
    model: ZopfliCostModel,
}

impl ZopfliWorkspace {
    /// Creates a workspace whose buffers are sized per block by `prepare`.
    pub(crate) fn new(alphabet_size: usize) -> Self {
        Self {
            nodes: Vec::new(),
            queue: StartPosQueue::default(),
            scratch: Vec::new(),
            arena: Vec::new(),
            num_matches: Vec::new(),
            model: ZopfliCostModel::new(alphabet_size),
        }
    }

    /// Sizes every buffer for a block of `num_bytes` and clears the nodes.
    fn prepare(&mut self, num_bytes: usize, alphabet_size: usize) {
        self.nodes.clear();
        self.nodes
            .resize(num_bytes.saturating_add(1), ZopfliNode::default());
        self.queue.clear();
        self.scratch.clear();
        self.model.reserve(num_bytes, alphabet_size);
    }

    /// Resets the nodes and prices the block for one quality-eleven pass:
    /// from the literal costs alone, or from the `previous` pass's commands.
    fn start_pass(
        &mut self,
        span: RingSpan<'_>,
        previous: Option<&[Command]>,
        last_insert_len: usize,
    ) {
        self.reset_nodes(span.len);
        match previous {
            None => self
                .model
                .set_from_literal_costs(span.pos, span.data, span.mask, span.len),
            Some(commands) => self
                .model
                .set_from_commands(span, commands, last_insert_len),
        }
    }

    /// Resets the nodes to the stub without touching anything else.
    fn reset_nodes(&mut self, num_bytes: usize) {
        self.nodes.clear();
        self.nodes
            .resize(num_bytes.saturating_add(1), ZopfliNode::default());
    }
}

/// Evaluates the positions after block offset `i` that a copy of `skip`
/// bytes covers, without expanding them, and returns the last offset reached.
///
/// `covered` sees each evaluated offset.
#[inline]
fn evaluate_covered(
    ctx: &UpdateContext<'_>,
    dp: &mut DpState<'_>,
    i: usize,
    skip: usize,
    mut covered: impl FnMut(usize),
) -> usize {
    let mut i = i;
    let mut remaining = skip.saturating_sub(1);
    while remaining != 0 {
        i = i.saturating_add(1);
        if i.saturating_add(HASH_TYPE_LENGTH) > ctx.num_bytes {
            break;
        }
        evaluate_node(ctx, ctx.gap, i, dp);
        covered(i);
        remaining = remaining.saturating_sub(1);
    }
    i
}

/// Runs the dynamic program over precomputed matches (`ZopfliIterate`).
///
/// Quality eleven's inner loop: every position's matches are already in the
/// arena, so this only prices them.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors ZopfliIterate; measured: taking UpdateContext and DpState from the \
              caller instead added 2.7% instructions at quality 11 on target/work/r4 \
              (9.54G to 9.80G)"
)]
fn zopfli_iterate<S: Simd, const ENABLE_PREFIX: bool, const INDEPENDENT: bool>(
    simd: S,
    num_bytes: usize,
    position: usize,
    ringbuffer: &[u8],
    ringbuffer_mask: usize,
    params: &HqParams,
    gap: usize,
    starting_dist_cache: &[i32; 4],
    model: &ZopfliCostModel,
    num_matches: &[u32],
    arena: &[BackwardMatch],
    queue: &mut StartPosQueue,
    nodes: &mut [ZopfliNode],
) -> usize {
    let ctx = &UpdateContext {
        num_bytes,
        block_start: position,
        ringbuffer,
        ringbuffer_mask,
        params,
        max_backward_limit: params.max_backward_limit(),
        starting_dist_cache,
        gap,
    };
    let mut dp = DpState {
        model,
        queue,
        nodes,
    };
    let num_bytes = ctx.num_bytes;
    let max_zopfli_len = ctx.params.max_zopfli_len();

    if let Some(first) = dp.nodes.first_mut() {
        first.length = 0;
        first.set_cost(0.0);
    }
    dp.queue.clear();

    let mut cur_match_pos = 0usize;
    let mut i = 0usize;
    while i.saturating_add(3) < num_bytes {
        let count = u32_to_usize(at(num_matches, i));
        let matches = sub(arena, cur_match_pos..cur_match_pos.saturating_add(count));
        let mut skip =
            update_nodes::<_, ENABLE_PREFIX, INDEPENDENT, true>(simd, ctx, i, matches, &mut dp);
        if skip < LONG_COPY_QUICK_STEP {
            skip = 0;
        }
        cur_match_pos = cur_match_pos.saturating_add(count);
        if let [only] = matches
            && only.length() > max_zopfli_len
        {
            skip = skip.max(only.length());
        }
        // The positions a long copy covers are only evaluated, not expanded.
        i = evaluate_covered(ctx, &mut dp, i, skip, |covered| {
            cur_match_pos = cur_match_pos.saturating_add(u32_to_usize(at(num_matches, covered)));
        });
        i = i.saturating_add(1);
    }
    compute_shortest_path_from_nodes(num_bytes, dp.nodes)
}

/// Quality ten's inner loop: one tree query per position, priced immediately
/// and then thrown away.
fn zopfli_compute_shortest_path<S: Simd, const ENABLE_PREFIX: bool, const INDEPENDENT: bool>(
    simd: S,
    block: ZopfliBlock<'_>,
    starting_dist_cache: &[i32; 4],
    matcher: &mut BinaryTreeMatcher,
    workspace: &mut ZopfliWorkspace,
) -> usize {
    let (params, attached) = (block.params, block.attached);
    let RingSpan {
        data: ringbuffer,
        pos: position,
        mask: ringbuffer_mask,
        len: num_bytes,
    } = block.span;
    let max_backward_limit = params.max_backward_limit();
    let max_zopfli_len = params.max_zopfli_len();
    // Without `ENABLE_PREFIX` the attachment is a compile-time `None`, so
    // every prefix test below folds away and `gap` is a constant zero.
    let attached = if ENABLE_PREFIX { attached } else { None };
    let gap = attached.map_or(0, SharedContextInner::total_size);
    let search = MatchSearch {
        ringbuffer,
        ringbuffer_mask,
        position,
        num_bytes,
        max_backward_limit,
        gap,
        max_distance: u32_to_usize(params.dist.max_distance),
        short_scan: params.short_scan(),
        attached,
    };
    let ZopfliWorkspace {
        nodes,
        queue,
        scratch,
        model,
        ..
    } = workspace;
    if let Some(first) = nodes.first_mut() {
        first.length = 0;
        first.set_cost(0.0);
    }
    model.set_from_literal_costs(position, ringbuffer, ringbuffer_mask, num_bytes);
    queue.clear();
    let mut dp = DpState {
        model,
        queue,
        nodes,
    };

    let ctx = UpdateContext {
        num_bytes,
        block_start: position,
        ringbuffer,
        ringbuffer_mask,
        params,
        max_backward_limit,
        starting_dist_cache,
        gap,
    };

    let mut i = 0usize;
    while i.saturating_add(HASH_TYPE_LENGTH - 1) < num_bytes {
        scratch.clear();
        search.find::<S, INDEPENDENT>(simd, matcher, i, scratch);
        // A copy longer than the cap makes every shorter candidate irrelevant.
        if let Some(&longest) = scratch.last()
            && longest.length() > max_zopfli_len
        {
            scratch.clear();
            scratch.push(longest);
        }

        let mut skip =
            update_nodes::<_, ENABLE_PREFIX, INDEPENDENT, false>(simd, &ctx, i, scratch, &mut dp);
        if skip < LONG_COPY_QUICK_STEP {
            skip = 0;
        }
        if let [only] = scratch.as_slice()
            && only.length() > max_zopfli_len
        {
            skip = skip.max(only.length());
        }
        if skip > 1 {
            // The tail of the copy still has to reach the tree, or later
            // positions would not see it.
            search.store_covered(simd, matcher, i, skip);
        }
        i = evaluate_covered(&ctx, &mut dp, i, skip, |_| {});
        i = i.saturating_add(1);
    }
    compute_shortest_path_from_nodes(num_bytes, dp.nodes)
}

/// Turns `num_bytes` of input at `position` into quality ten's commands.
///
/// Mirrors `BrotliCreateZopfliBackwardReferences`: one cost model, one pass.
pub(crate) fn create_zopfli_backward_references<
    S: Simd,
    const ENABLE_PREFIX: bool,
    const INDEPENDENT: bool,
>(
    simd: S,
    block: ZopfliBlock<'_>,
    matcher: &mut BinaryTreeMatcher,
    workspace: &mut ZopfliWorkspace,
    out: ZopfliOutput<'_>,
) {
    let ZopfliBlock {
        span:
            RingSpan {
                pos: position,
                len: num_bytes,
                ..
            },
        params,
        attached,
    } = block;
    let ZopfliOutput { state, commands } = out;
    workspace.prepare(num_bytes, u32_to_usize(params.dist.alphabet_size_limit));
    let starting_dist_cache = state.dist_cache;
    // Without `ENABLE_PREFIX` the attachment is a compile-time `None`, so
    // every prefix test below folds away and `gap` is a constant zero.
    let attached = if ENABLE_PREFIX { attached } else { None };
    let gap = attached.map_or(0, SharedContextInner::total_size);
    let block = ZopfliBlock { attached, ..block };
    zopfli_compute_shortest_path::<_, ENABLE_PREFIX, INDEPENDENT>(
        simd,
        block,
        &starting_dist_cache,
        matcher,
        workspace,
    );
    let block = BlockRef {
        num_bytes,
        block_start: position,
        params,
        gap,
    };
    create_commands(&block, &workspace.nodes, state, commands);
}

/// Turns `num_bytes` of input at `position` into quality eleven's commands.
///
/// Mirrors `BrotliCreateHqZopfliBackwardReferences`. Two things separate it
/// from quality ten: every position's matches are found once up front, and the
/// whole dynamic program runs twice, the second time priced by the commands
/// the first produced, which is a far better model than the literal-cost
/// estimate it started from.
pub(crate) fn create_hq_zopfli_backward_references<
    S: Simd,
    const ENABLE_PREFIX: bool,
    const INDEPENDENT: bool,
>(
    simd: S,
    block: ZopfliBlock<'_>,
    matcher: &mut BinaryTreeMatcher,
    workspace: &mut ZopfliWorkspace,
    out: ZopfliOutput<'_>,
) {
    let ZopfliBlock {
        span,
        params,
        attached,
    } = block;
    let RingSpan {
        data: ringbuffer,
        pos: position,
        mask: ringbuffer_mask,
        len: num_bytes,
    } = span;
    let ZopfliOutput { state, commands } = out;
    let alphabet_size = u32_to_usize(params.dist.alphabet_size_limit);
    workspace.prepare(num_bytes, alphabet_size);
    // Without `ENABLE_PREFIX` the attachment is a compile-time `None`, so
    // every prefix test below folds away and `gap` is a constant zero.
    let attached = if ENABLE_PREFIX { attached } else { None };
    let gap = attached.map_or(0, SharedContextInner::total_size);
    let search = MatchSearch {
        ringbuffer,
        ringbuffer_mask,
        position,
        num_bytes,
        max_backward_limit: params.max_backward_limit(),
        gap,
        max_distance: u32_to_usize(params.dist.max_distance),
        short_scan: params.short_scan(),
        attached,
    };
    collect_all_matches::<S, INDEPENDENT>(
        simd,
        &search,
        params.max_zopfli_len(),
        matcher,
        workspace,
    );

    // The state the second pass has to start from again.
    let orig_num_literals = state.num_literals;
    let orig_last_insert_len = state.last_insert_len;
    let orig_dist_cache = state.dist_cache;
    let orig_num_commands = commands.len();
    let block = BlockRef {
        num_bytes,
        block_start: position,
        params,
        gap,
    };

    for iteration in 0..2 {
        let previous = (iteration > 0).then(|| tail(commands, orig_num_commands));
        workspace.start_pass(span, previous, orig_last_insert_len);
        commands.truncate(orig_num_commands);
        state.num_literals = orig_num_literals;
        state.last_insert_len = orig_last_insert_len;
        state.dist_cache = orig_dist_cache;

        let ZopfliWorkspace {
            nodes,
            queue,
            arena,
            num_matches,
            model,
            ..
        } = workspace;
        zopfli_iterate::<_, ENABLE_PREFIX, INDEPENDENT>(
            simd,
            num_bytes,
            position,
            ringbuffer,
            ringbuffer_mask,
            params,
            gap,
            &orig_dist_cache,
            model,
            num_matches,
            arena,
            queue,
            nodes,
        );
        create_commands(&block, &workspace.nodes, state, commands);
    }
}

#[cfg(test)]
mod tests;
