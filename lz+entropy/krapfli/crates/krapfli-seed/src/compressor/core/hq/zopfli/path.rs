// SPDX-License-Identifier: MIT
//! The node bookkeeping of the dynamic program: distance shortcuts and caches,
//! queuing start positions, and turning the finished nodes into commands.

use alloc::vec::Vec;

use super::ZopfliState;
use crate::cast::{u32_bits_i32, u32_to_usize, usize_low_i32, usize_low_u32};
use crate::compressor::core::hq::cost::ZopfliCostModel;
use crate::compressor::core::hq::nodes::{PosData, StartPosQueue, ZopfliNode};
use crate::compressor::core::hq::params::HqParams;
use crate::shared::command::Command;
/// Returns the shortest copy that could still improve a later position.
///
/// Mirrors `ComputeMinimumCopyLength`. Anything shorter reaches a position that
/// is already cheaper to arrive at than the best case here, so it can be skipped
/// without pricing it. The cost floor rises by a bit at each copy-length code
/// bucket, because a longer copy needs an extra length bit.
#[inline]
pub(super) fn compute_minimum_copy_length(
    start_cost: f32,
    nodes: &[ZopfliNode],
    num_bytes: usize,
    pos: usize,
) -> usize {
    let mut min_cost = start_cost;
    let mut len = 2usize;
    let mut next_len_bucket = 4usize;
    let mut next_len_offset = 10usize;
    loop {
        let index = pos.saturating_add(len);
        let reachable =
            index <= num_bytes && nodes.get(index).is_some_and(|node| node.cost() <= min_cost);
        if !reachable {
            break;
        }
        len = len.saturating_add(1);
        if len == next_len_offset {
            min_cost += 1.0;
            next_len_offset = next_len_offset.saturating_add(next_len_bucket);
            next_len_bucket = next_len_bucket.saturating_mul(2);
        }
    }
    len
}

/// Returns the position whose command supplies the next cached distance.
///
/// Mirrors `ComputeDistanceShortcut`. A command that does not update the
/// distance cache (a dictionary reference, or one coded with the last
/// distance) is transparent: the shortcut points straight past it to whatever
/// did.
pub(super) fn compute_distance_shortcut(
    block_start: usize,
    pos: usize,
    max_backward_limit: usize,
    gap: usize,
    nodes: &[ZopfliNode],
) -> u32 {
    let Some(node) = nodes.get(pos) else {
        return 0;
    };
    let c_len = u32_to_usize(node.copy_length());
    let i_len = u32_to_usize(node.insert_length());
    let dist = u32_to_usize(node.copy_distance());
    if pos == 0 {
        0
    } else if dist.saturating_add(c_len) <= block_start.saturating_add(pos).saturating_add(gap)
        && dist <= max_backward_limit.saturating_add(gap)
        && node.distance_code() > 0
    {
        usize_low_u32(pos)
    } else {
        // The command that arrives here starts `c_len + i_len` bytes back.
        let start = pos.saturating_sub(c_len).saturating_sub(i_len);
        nodes.get(start).map_or(0, ZopfliNode::shortcut)
    }
}

/// Fills `dist_cache` with the four distances in effect at `pos`.
///
/// Mirrors `ComputeDistanceCache`, walking the shortcut chain backwards until
/// it has four distances or runs out of block, then falling back on the cache
/// the block started with.
pub(super) fn compute_distance_cache(
    pos: usize,
    starting_dist_cache: &[i32; 4],
    nodes: &[ZopfliNode],
    dist_cache: &mut [i32; 4],
) {
    let mut filled = 0usize;
    let mut p = nodes
        .get(pos)
        .map_or(0, |node| u32_to_usize(node.shortcut()));
    for slot in dist_cache.iter_mut() {
        if p == 0 {
            break;
        }
        let Some(node) = nodes.get(p) else {
            break;
        };
        let i_len = u32_to_usize(node.insert_length());
        let c_len = u32_to_usize(node.copy_length());
        *slot = u32_bits_i32(node.copy_distance());
        filled = filled.saturating_add(1);
        // The shortcut invariant guarantees `p >= c_len + i_len >= 2`.
        let start = p.saturating_sub(c_len).saturating_sub(i_len);
        p = nodes
            .get(start)
            .map_or(0, |node| u32_to_usize(node.shortcut()));
    }
    // The fallback reads the saved cache from *its* beginning, not from the
    // slot being filled: whatever the chain could not supply is taken in order
    // from the distances the block started with. Indexing both sides in
    // parallel would put the wrong distance behind every short code.
    for (slot, &distance) in dist_cache.iter_mut().skip(filled).zip(starting_dist_cache) {
        *slot = distance;
    }
}

/// Records `pos`'s distance shortcut and queues it if it is worth starting from.
///
/// Mirrors `EvaluateNode`. Reading the cost has to happen first: computing the
/// shortcut overwrites it, since the two share a word.
///
/// `gap` is `ctx.gap`, passed apart so a caller without an attached prefix can
/// hand in a compile-time zero.
pub(super) fn evaluate_node(ctx: &UpdateContext<'_>, gap: usize, pos: usize, dp: &mut DpState<'_>) {
    let UpdateContext {
        block_start,
        max_backward_limit,
        starting_dist_cache,
        ..
    } = *ctx;
    let DpState {
        model,
        ref mut queue,
        ref mut nodes,
    } = *dp;
    let Some(node_cost) = nodes.get(pos).map(ZopfliNode::cost) else {
        return;
    };
    let shortcut = compute_distance_shortcut(block_start, pos, max_backward_limit, gap, nodes);
    if let Some(node) = nodes.get_mut(pos) {
        node.set_shortcut(shortcut);
    }
    // Only a position cheaper than spelling everything out as literals is worth
    // starting a command from.
    if node_cost <= model.literal_costs(0, pos) {
        let mut posdata = PosData {
            pos,
            distance_cache: [0; 4],
            cost: node_cost,
            costdiff: node_cost - model.literal_costs(0, pos),
        };
        compute_distance_cache(pos, starting_dist_cache, nodes, &mut posdata.distance_cache);
        queue.push(posdata);
    }
}

/// The cost model, the start queue and the nodes one pass works on.
pub(super) struct DpState<'a> {
    pub(super) model: &'a ZopfliCostModel,
    pub(super) queue: &'a mut StartPosQueue,
    pub(super) nodes: &'a mut [ZopfliNode],
}

/// Everything `update_nodes` needs that does not change between positions.
pub(super) struct UpdateContext<'a> {
    pub(super) num_bytes: usize,
    pub(super) block_start: usize,
    pub(super) ringbuffer: &'a [u8],
    pub(super) ringbuffer_mask: usize,
    pub(super) params: &'a HqParams,
    pub(super) max_backward_limit: usize,
    pub(super) starting_dist_cache: &'a [i32; 4],
    /// Total attached prefix bytes; the reference's `gap`, zero without one.
    pub(super) gap: usize,
}

/// Turns the finished node array into a forward chain of commands.
///
/// Mirrors `ComputeShortestPathFromNodes`: walk back from the end along the
/// command that reached each node, writing into each node the length of the
/// command that follows it.
pub(super) fn compute_shortest_path_from_nodes(
    num_bytes: usize,
    nodes: &mut [ZopfliNode],
) -> usize {
    let mut index = num_bytes;
    let mut num_commands = 0usize;
    // Trailing literals are not a command; back up over them. Node zero has
    // length zero, so the walk stops there.
    while nodes
        .get(index)
        .is_some_and(|node| node.insert_length() == 0 && node.length == 1)
    {
        let Some(previous) = index.checked_sub(1) else {
            break;
        };
        index = previous;
    }
    if let Some(node) = nodes.get_mut(index) {
        node.set_next(u32::MAX);
    }
    while index != 0 {
        // A missing node ends the walk at the start.
        let len = nodes
            .get(index)
            .map_or(index, |node| u32_to_usize(node.command_length()));
        if len == 0 {
            break;
        }
        index = index.saturating_sub(len);
        if let Some(node) = nodes.get_mut(index) {
            node.set_next(usize_low_u32(len));
        }
        num_commands = num_commands.saturating_add(1);
    }
    num_commands
}

/// The block a pass's commands are emitted for.
pub(super) struct BlockRef<'a> {
    pub(super) num_bytes: usize,
    pub(super) block_start: usize,
    pub(super) params: &'a HqParams,
    /// Total attached prefix bytes; zero without one.
    pub(super) gap: usize,
}

/// Walks the chosen path forward, emitting commands.
///
/// Mirrors `BrotliZopfliCreateCommands`, including its distance-cache update:
/// a dictionary reference and a copy coded with the last distance both leave
/// the cache alone.
pub(super) fn create_commands(
    block: &BlockRef<'_>,
    nodes: &[ZopfliNode],
    state: &mut ZopfliState,
    commands: &mut Vec<Command>,
) {
    let params = block.params;
    let max_backward_limit = params.max_backward_limit();
    let mut pos = 0usize;
    let mut offset = nodes.first().map_or(u32::MAX, ZopfliNode::next);
    let mut first = true;

    while offset != u32::MAX {
        let Some(next) = nodes.get(pos.saturating_add(u32_to_usize(offset))) else {
            break;
        };
        let copy_length = u32_to_usize(next.copy_length());
        let mut insert_length = u32_to_usize(next.insert_length());
        pos = pos.saturating_add(insert_length);
        offset = next.next();
        if first {
            insert_length = insert_length.saturating_add(state.last_insert_len);
            state.last_insert_len = 0;
            first = false;
        }

        let distance = u32_to_usize(next.copy_distance());
        let len_code = u32_to_usize(next.length_code());
        let dictionary_start = block
            .block_start
            .saturating_add(pos)
            .min(max_backward_limit);
        let is_dictionary = distance > dictionary_start.saturating_add(block.gap);
        let dist_code = u32_to_usize(next.distance_code());

        commands.push(Command::new(
            &params.dist,
            insert_length,
            copy_length,
            usize_low_i32(len_code).saturating_sub(usize_low_i32(copy_length)),
            dist_code,
        ));

        if !is_dictionary && dist_code > 0 {
            state.dist_cache[3] = state.dist_cache[2];
            state.dist_cache[2] = state.dist_cache[1];
            state.dist_cache[1] = state.dist_cache[0];
            state.dist_cache[0] = usize_low_i32(distance);
        }

        state.num_literals = state.num_literals.saturating_add(insert_length);
        pos = pos.saturating_add(copy_length);
    }
    state.last_insert_len = state
        .last_insert_len
        .saturating_add(block.num_bytes.saturating_sub(pos));
}
