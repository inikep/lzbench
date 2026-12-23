// SPDX-License-Identifier: MIT
//! Pricing every command that could start at one position (`UpdateNodes`).

use crate::simd::Simd;

use super::path::{DpState, UpdateContext, compute_minimum_copy_length, evaluate_node};
use super::probe::{CACHE_PROBES, ProbeMemo};
use crate::cast::{low_u8, u32_to_f32, u32_to_usize, usize_low_u32};
use crate::compressor::core::cache_probe::{ProbeSite, derived_distances};
use crate::compressor::core::hq::cost::ZopfliCostModel;
use crate::compressor::core::hq::h10::BackwardMatch;
use crate::compressor::core::hq::nodes::{INFINITY, NodeCommand, ZopfliNode};
use crate::ix::{at, set, sub};
use crate::shared::command::{copy_length_code, insert_length_code, prefix_encode_copy_distance};
use crate::shared::distance::NUM_DISTANCE_SHORT_CODES;
use crate::shared::format::{COPY_EXTRA, INS_EXTRA};
use crate::shared::match_len::find_match_length;
/// What one position's cache probes need, fixed for the whole position.
pub(super) struct CacheSearch<'a> {
    pub(super) site: ProbeSite<'a>,
    /// The addressable ring, as in `site`.
    pub(super) window: &'a [u8],
    pub(super) ringbuffer: &'a [u8],
    pub(super) mask: usize,
    pub(super) cur_ix: usize,
    pub(super) cur_ix_masked: usize,
    pub(super) max_distance: usize,
    /// Bytes left in the block from this position.
    pub(super) max_len: usize,
    /// The shortest copy that could still improve a later position.
    pub(super) min_len: usize,
}

impl CacheSearch<'_> {
    /// Returns the first code in `pending` whose distance reaches a copy
    /// longer than `best_len`, with that distance and the copy's length.
    ///
    /// `continuation` is the byte at `best_len` such a copy has to agree on.
    #[expect(
        clippy::inline_always,
        reason = "measured at quality 11: plain #[inline] here costs more instructions \
                  (+1.0% on text, though 2.2% fewer on random data; kept for text)"
    )]
    #[inline(always)]
    pub(super) fn first_longer<S: Simd>(
        &self,
        simd: S,
        mut pending: u32,
        cache: &[i32; 4],
        (best_len, continuation): (usize, u8),
    ) -> Option<(usize, usize, usize)> {
        while pending != 0 {
            let code = u32_to_usize(pending.trailing_zeros());
            // Clears the lowest set bit; `pending` is not zero.
            pending &= pending.wrapping_sub(1);
            let Some(probe) = CACHE_PROBES.get(code) else {
                continue;
            };
            let backward = probe.distance(cache);
            // One unsigned compare admits exactly `1..=max_distance`: a zero
            // distance wraps below it and a negative one wraps above, and every
            // ordinary window distance is also within the dictionary bound the
            // reference tests first.
            if backward.wrapping_sub(1) >= self.max_distance {
                continue;
            }
            // An ordinary backward reference into the window, measured only
            // when it can beat `best_len`. The candidate set may hold codes
            // this rejects. `backward` is at most `cur_ix`.
            let prev_ix = self.cur_ix.wrapping_sub(backward) & self.mask;
            if self.window.get(prev_ix.saturating_add(best_len)) != Some(&continuation) {
                continue;
            }
            let len = find_match_length(
                simd,
                self.ringbuffer,
                prev_ix,
                self.cur_ix_masked,
                self.max_len,
            );
            // The continuation byte is only a filter: earlier bytes can
            // disagree, leaving no newly reachable copy length.
            if len > best_len {
                return Some((code, backward, len));
            }
        }
        None
    }
}

/// The prices of commands from one start position to the copies after `pos`.
pub(super) struct Pricing<'m, 'n> {
    pub(super) model: &'m ZopfliCostModel,
    pub(super) nodes: &'n mut [ZopfliNode],
    /// Copy-code prices for short blocks; see [`ZopfliCostModel::command_costs`].
    pub(super) scratch: [f32; 32],
    pub(super) pos: usize,
    /// The start position commands are priced from.
    pub(super) start: usize,
    pub(super) inscode: u16,
    /// Cost of reaching `pos` from `start` before the copy is priced.
    pub(super) base_cost: f32,
    /// The longest copy recorded so far.
    pub(super) result: usize,
}

impl Pricing<'_, '_> {
    /// Prices commands from `start`, whose cost difference is `start_costdiff`.
    #[inline]
    pub(super) fn begin(&mut self, start: usize, start_costdiff: f32) {
        self.start = start;
        self.inscode = insert_length_code(self.pos.saturating_sub(start));
        self.base_cost = start_costdiff
            + u32_to_f32(at(&INS_EXTRA, usize::from(self.inscode)))
            + self.model.literal_costs(0, self.pos);
    }

    /// Prices every length from `best_len + 1` to `len` of the copy short code
    /// `code` makes at `backward`.
    #[inline]
    pub(super) fn price_cache_copy(
        &mut self,
        code: usize,
        backward: usize,
        (best_len, len): (usize, usize),
    ) {
        let Self {
            model,
            nodes,
            scratch,
            pos,
            start,
            inscode,
            base_cost,
            result,
        } = self;
        let (pos, start, inscode, base_cost) = (*pos, *start, *inscode, *base_cost);
        let dist_cost = base_cost + model.distance_cost(code);
        let command_costs = model.command_costs(inscode, code == 0, scratch);
        // The node array extends one past the block, so the range is always
        // inside it; an empty one prices nothing.
        let first = pos.saturating_add(best_len).saturating_add(1);
        let Some(reached) = nodes.get_mut(first..=pos.saturating_add(len)) else {
            return;
        };
        let cheap_insert = code == 0 && inscode < 8;
        let short_code = code.saturating_add(1);
        let mut longest = *result;
        for (l, node) in (best_len.saturating_add(1)..).zip(reached) {
            let copycode = copy_length_code(l);
            let cost = if cheap_insert && copycode < 16 {
                base_cost
            } else {
                dist_cost
            } + u32_to_f32(at(&COPY_EXTRA, usize::from(copycode)))
                + at(command_costs, usize::from(copycode) & 31);
            if cost < node.cost() {
                let command = NodeCommand {
                    pos,
                    start_pos: start,
                    len: l,
                    len_code: l,
                    dist: backward,
                    short_code,
                };
                node.record(command, cost);
                longest = longest.max(l);
            }
        }
        *result = longest;
    }

    /// Replays the probe hits of an earlier start at this position whose
    /// distance cache equals `cache`, returning whether there was one.
    ///
    /// Otherwise opens slot `k` of `memo` for this start's own hits.
    #[inline]
    pub(super) fn replay(&mut self, memo: &mut ProbeMemo, k: usize, cache: &[i32; 4]) -> bool {
        let previous = (0..k).find(|&j| memo.caches.get(j) == Some(cache));
        let Some(j) = previous else {
            set(&mut memo.caches, k, *cache);
            let start = memo.start_of(k);
            set(&mut memo.ends, k, low_u8(start));
            return false;
        };
        let to = usize::from(at(&memo.ends, j));
        for &(code, best_len, len) in sub(&memo.hits, memo.start_of(j)..to) {
            let code = usize::from(code);
            let Some(probe) = CACHE_PROBES.get(code) else {
                continue;
            };
            let lens = (u32_to_usize(best_len), u32_to_usize(len));
            self.price_cache_copy(code, probe.distance(cache), lens);
        }
        set(&mut memo.caches, k, [0, 0, 0, 0]);
        let start = memo.start_of(k);
        set(&mut memo.ends, k, low_u8(start));
        true
    }

    /// Prices the matches the tree found, from the current start.
    #[inline]
    pub(super) fn price_matches(
        &mut self,
        matches: &[BackwardMatch],
        min_len: usize,
        limits: &MatchLimits,
    ) {
        let mut len = min_len;
        for &m in matches {
            len = self.price_match(m, len, limits);
        }
    }

    /// Prices the lengths from `len` up to `m`'s own, returning the first
    /// length the next match has to price from.
    #[inline]
    pub(super) fn price_match(
        &mut self,
        m: BackwardMatch,
        len: usize,
        limits: &MatchLimits,
    ) -> usize {
        let model = self.model;
        let dist = u32_to_usize(m.distance);
        let is_dictionary_match = dist > limits.dictionary_limit;
        // Every cached distance has been tried already, so these are always
        // written with a full distance code.
        let dist_code = dist
            .saturating_add(u32_to_usize(NUM_DISTANCE_SHORT_CODES))
            .saturating_sub(1);
        let (dist_symbol, _) =
            prefix_encode_copy_distance(dist_code, limits.num_direct, limits.postfix_bits);
        let distnumextra = u32::from(dist_symbol >> 10);
        let dist_cost = self.base_cost
            + u32_to_f32(distnumextra)
            + model.distance_cost(usize::from(dist_symbol & 0x3FF));

        // Try every copy length up to this match's. A dictionary word has
        // only one meaningful length, and a very long copy is not worth
        // examining shorter prefixes of.
        let max_match_len = m.length();
        let mut len = len;
        if len < max_match_len && (is_dictionary_match || max_match_len > limits.max_zopfli_len) {
            len = max_match_len;
        }
        if len > max_match_len {
            return len;
        }
        let (pos, start) = (self.pos, self.start);
        let command_costs = model.command_costs(self.inscode, false, &mut self.scratch);
        let Some(reached) = self
            .nodes
            .get_mut(pos.saturating_add(len)..=pos.saturating_add(max_match_len))
        else {
            return max_match_len.saturating_add(1);
        };
        let mut longest = self.result;
        for (l, node) in (len..).zip(reached) {
            let len_code = if is_dictionary_match {
                m.length_code()
            } else {
                l
            };
            let copycode = copy_length_code(len_code);
            let cost = dist_cost
                + u32_to_f32(at(&COPY_EXTRA, usize::from(copycode)))
                + at(command_costs, usize::from(copycode) & 31);
            if cost < node.cost() {
                let command = NodeCommand {
                    pos,
                    start_pos: start,
                    len: l,
                    len_code,
                    dist,
                    short_code: 0,
                };
                node.record(command, cost);
                longest = longest.max(l);
            }
        }
        self.result = longest;
        max_match_len.saturating_add(1)
    }
}

/// What pricing the tree's matches needs beyond the start position.
pub(super) struct MatchLimits {
    /// A distance past this is a dictionary reference.
    pub(super) dictionary_limit: usize,
    pub(super) max_zopfli_len: usize,
    pub(super) num_direct: u32,
    pub(super) postfix_bits: u32,
}

/// Prices the copies reachable through `cache`, the distance cache of the
/// current start, recording each hit in `memo` when one is given.
#[expect(
    clippy::inline_always,
    reason = "measured at quality 11: plain #[inline] here costs more instructions \
              (+11.7% on text, +17.0% on random data)"
)]
#[inline(always)]
pub(super) fn probe_cache<S: Simd, const ENABLE_PREFIX: bool, const INDEPENDENT: bool>(
    search: &CacheSearch<'_>,
    simd: S,
    cache: &[i32; 4],
    mut memo: Option<(&mut ProbeMemo, usize)>,
    pricing: &mut Pricing<'_, '_>,
) {
    // An independent fragment carries no distance cache.
    if INDEPENDENT {
        return;
    }
    let mut best_len = search.min_len.saturating_sub(1);
    // Codes below `next_code` have been tried at the current `best_len`; each
    // time a copy extends it, the rest are filtered again against the new
    // continuation byte, as the reference's sequential loop does.
    let mut next_code = 0u32;
    let distances = derived_distances(simd, cache);
    while best_len < search.max_len {
        // The byte a longer copy would have to agree on; a copy that would run
        // off the ring ends the search.
        let Some(&continuation) = search
            .window
            .get(search.cur_ix_masked.saturating_add(best_len))
        else {
            break;
        };
        let found =
            search
                .site
                .candidates::<S, true>(simd, distances, cache, (best_len, continuation));
        // With an attached prefix, a distance outside the window is the
        // prefix arm's to decide, whatever its byte.
        let admitted = if ENABLE_PREFIX {
            found.agree & found.valid | !found.valid
        } else {
            found.agree & found.valid
        };
        let pending = u32::from(admitted) & (u32::MAX << next_code);
        let Some((code, backward, len)) =
            search.first_longer(simd, pending, cache, (best_len, continuation))
        else {
            break;
        };
        if let Some((memo, slot)) = memo.as_mut() {
            memo.record(*slot, code, best_len, len);
        }
        pricing.price_cache_copy(code, backward, (best_len, len));
        best_len = len;
        next_code = usize_low_u32(code).saturating_add(1);
    }
}

/// Prices every command that could start at `pos`, returning the longest copy.
///
/// Mirrors `UpdateNodes`. The two halves are the reference's: first the copies
/// reachable through the distance cache, from each of the queued start
/// positions in turn, then the matches the tree found, but only from the two
/// cheapest starts, because a further start with the same distances rarely
/// pays.
///
/// With `MEMO` (quality 11, which queues several starts) a start whose
/// distance cache equals an earlier start's at this position replays that
/// start's probe hits from `memo` instead of probing again: the probes read
/// only the cache and the input, so they find the same copies, and only the
/// prices, which depend on the start, are recomputed, in the same order.
/// Quality 10 queues one start and builds without it.
pub(super) fn update_nodes<
    S: Simd,
    const ENABLE_PREFIX: bool,
    const INDEPENDENT: bool,
    const MEMO: bool,
>(
    simd: S,
    ctx: &UpdateContext<'_>,
    pos: usize,
    matches: &[BackwardMatch],
    dp: &mut DpState<'_>,
) -> usize {
    let cur_ix = ctx.block_start.saturating_add(pos);
    let max_distance = cur_ix.min(ctx.max_backward_limit);
    // Without an attached prefix the gap is a compile-time zero.
    let gap = if ENABLE_PREFIX { ctx.gap } else { 0 };
    let dictionary_start = cur_ix.min(ctx.max_backward_limit);
    // The addressable ring: a probe past its mask is the reference's
    // out-of-window test, and a shorter buffer is never probed past
    // what it holds.
    let window = ctx
        .ringbuffer
        .get(..=ctx.ringbuffer_mask)
        .unwrap_or(ctx.ringbuffer);
    let max_iters = ctx.params.max_zopfli_candidates();

    evaluate_node(ctx, gap, pos, dp);

    let min_len = {
        let posdata = dp.queue.at(0);
        let min_cost =
            posdata.cost + dp.model.min_cost_cmd() + dp.model.literal_costs(posdata.pos, pos);
        compute_minimum_copy_length(min_cost, dp.nodes, ctx.num_bytes, pos)
    };
    let search = CacheSearch {
        site: ProbeSite {
            window,
            cur_ix,
            mask: ctx.ringbuffer_mask,
            max_distance,
        },
        window,
        ringbuffer: ctx.ringbuffer,
        mask: ctx.ringbuffer_mask,
        cur_ix,
        cur_ix_masked: cur_ix & ctx.ringbuffer_mask,
        max_distance,
        max_len: ctx.num_bytes.saturating_sub(pos),
        min_len,
    };
    let limits = MatchLimits {
        dictionary_limit: dictionary_start.saturating_add(gap),
        max_zopfli_len: ctx.params.max_zopfli_len(),
        num_direct: ctx.params.dist.num_direct,
        postfix_bits: ctx.params.dist.postfix_bits,
    };
    let queue = &mut *dp.queue;
    let mut pricing = Pricing {
        model: dp.model,
        nodes: &mut *dp.nodes,
        scratch: [INFINITY; 32],
        pos,
        start: 0,
        inscode: 0,
        base_cost: 0.0,
        result: 0,
    };
    let memoize = MEMO && !INDEPENDENT && max_iters > 1;

    // Command starts in order of increasing cost difference.
    for k in 0..max_iters.min(queue.len()) {
        let posdata = *queue.at(k);
        let cache = posdata.distance_cache;
        pricing.begin(posdata.pos, posdata.costdiff);

        // A cache already probed at this position: replay its hits.
        let replayed = memoize && pricing.replay(&mut queue.memo, k, &cache);
        if !replayed {
            // Copies reachable through this start position's distance cache.
            let memo = memoize.then_some((&mut queue.memo, k));
            probe_cache::<S, ENABLE_PREFIX, INDEPENDENT>(&search, simd, &cache, memo, &mut pricing);
        }

        // Beyond the second start position only new cached distances help, and
        // those have just been tried.
        if k >= 2 {
            continue;
        }
        pricing.price_matches(matches, min_len, &limits);
    }
    pricing.result
}

#[cfg(test)]
mod tests;
