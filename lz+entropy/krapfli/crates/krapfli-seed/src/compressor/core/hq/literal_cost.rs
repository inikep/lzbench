// SPDX-License-Identifier: MIT
//! Estimating what each literal of a block would cost to code.
//!
//! Ports `c/enc/literal_cost.c` from the pinned reference (`google/brotli`
//! v1.2.0, commit `028fb5a`).
//!
//! The Zopfli search needs a price for every literal before it knows what the
//! prefix codes will be, so it estimates one from a sliding window of the
//! surrounding bytes. The estimate is deliberately not the true entropy: the
//! constants below (the window widths, the two additive nudges, the halving
//! below one bit, the prologue surcharge) were tuned by the reference against
//! its corpora, and the dynamic program compares the results directly, so each
//! is part of the output contract.

use alloc::vec::Vec;

use alloc::boxed::Box;

use super::utf8::is_mostly_utf8;
use crate::cast::{f64_to_f32, u32_to_usize, usize_to_f64};
use crate::ix::{at, head, head_mut};
use crate::shared::fast_log::log2;
use crate::shared::tables::LOG2_TABLE;

/// Half-width of the sliding window used for UTF-8 text.
const UTF8_WINDOW_HALF: usize = 495;

/// Half-width of the sliding window used for everything else.
const BINARY_WINDOW_HALF: usize = 2000;

/// Bytes over which the first-byte surcharge is applied.
const PROLOGUE_LENGTH: usize = 2000;

/// Surcharge per byte across the prologue.
const PROLOGUE_MULTIPLIER: f64 = 0.35 / 2000.0;

/// Flat surcharge at the very first byte of the prologue.
const PROLOGUE_BASE: f64 = 0.35;

/// Nudge added to every UTF-8 literal cost.
const UTF8_NUDGE: f64 = 0.02905;

/// Nudge added to every non-UTF-8 literal cost.
const BINARY_NUDGE: f64 = 0.029;

/// Number of position classes the UTF-8 model keys its histograms on.
const UTF8_POSITIONS: usize = 3;

/// One past the largest count either model takes a logarithm of.
///
/// A window holds at most `2 * half` bytes, and every count the models look
/// up (the window size or one symbol's share of it) is bounded by that. The
/// binary window is the wider one, so it bounds both models.
const LOG2_WINDOW_END: usize = 2 * BINARY_WINDOW_HALF + 1;

/// Logarithms past [`LOG2_TABLE`], one per count in `256..LOG2_WINDOW_END`.
const LOG2_TAIL_LEN: usize = LOG2_WINDOW_END - LOG2_TABLE.len();

// The UTF-8 window must fit inside the bound the binary window sets.
const _: () = assert!(UTF8_WINDOW_HALF <= BINARY_WINDOW_HALF);

/// Scratch the estimator needs, allocated once per stream.
///
/// Three histograms, because the UTF-8 model keys on position within a
/// sequence; the binary model uses only the first. The block copy is used
/// only when a block wraps the ring buffer, so the pricing loops always read
/// through one contiguous slice.
///
/// The logarithm tail is built by the first block long enough to need it, so
/// a stream of short blocks never pays for computing it.
pub(crate) struct LiteralCostArena {
    histogram: Vec<u32>,
    block: Vec<u8>,
    log2_tail: Option<Box<[f64; LOG2_TAIL_LEN]>>,
}

impl LiteralCostArena {
    #[cfg(test)]
    /// Counts the histogram, block-copy and logarithm-tail allocations.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.histogram.capacity() * size_of::<u32>()
            + self.block.capacity()
            + self
                .log2_tail
                .as_ref()
                .map_or(0, |_| LOG2_TAIL_LEN * size_of::<f64>())
    }
}

impl Default for LiteralCostArena {
    /// Returns zeroed histograms, an empty block copy and no logarithm tail.
    fn default() -> Self {
        Self {
            histogram: crate::checked::filled(0u32, UTF8_POSITIONS * 256),
            block: Vec::new(),
            log2_tail: None,
        }
    }
}

/// Builds [`log2`] for every count in `256..LOG2_WINDOW_END`.
///
/// Collecting writes each value once, without zeroing the allocation first.
/// The range has exactly the array's length, so the conversion cannot fail;
/// if it did, the lookup would compute every count past the table instead.
fn build_log2_tail() -> Option<Box<[f64; LOG2_TAIL_LEN]>> {
    let tail: Box<[f64]> = (LOG2_TABLE.len()..LOG2_WINDOW_END).map(log2).collect();
    tail.try_into().ok()
}

/// `FastLog2` for the counts a sliding window can hold.
///
/// The per-literal loops take two logarithms per byte, and the library call
/// past [`LOG2_TABLE`] costs more than the rest of a position. Reading the
/// precomputed tail instead gives the same `f64`, so nothing is rounded
/// differently. Both lengths are part of the types, so the bound checks
/// compare against constants; a count past the tail, or a block too short to
/// have built it, falls back to computing the value with [`log2`].
#[derive(Clone, Copy)]
struct WindowLog2<'a> {
    tail: Option<&'a [f64; LOG2_TAIL_LEN]>,
}

impl WindowLog2<'_> {
    #[inline]
    fn get(self, count: usize) -> f64 {
        if let Some(&log) = LOG2_TABLE.get(count) {
            return log;
        }
        // `count` is at least the table length here.
        let index = count.wrapping_sub(LOG2_TABLE.len());
        match self.tail.and_then(|tail| tail.get(index)) {
            Some(&log) => log,
            None => log2(count),
        }
    }
}

/// Returns `pos..pos + len` of the ring buffer as one contiguous slice.
///
/// The bytes are borrowed from `data` when the block does not wrap, which is
/// every block of a one-shot stream, and copied into `scratch` otherwise.
/// Every read the estimators make lies inside this range, so this is the only
/// place the ring-buffer mask is applied.
pub(crate) fn contiguous_block<'a>(
    data: &'a [u8],
    pos: usize,
    mask: usize,
    len: usize,
    scratch: &'a mut Vec<u8>,
) -> &'a [u8] {
    let end = pos.saturating_add(len);
    let direct = end <= data.len() && (end.saturating_sub(1) <= mask || len == 0);
    if let (true, Some(block)) = (direct, data.get(pos..end)) {
        return block;
    }
    scratch.clear();
    scratch.extend((pos..end).map(|index| data.get(index & mask).copied().unwrap_or(0)));
    scratch
}

/// Returns which byte of a UTF-8 sequence comes next (`UTF8Position`).
///
/// `clamp` is the widest sequence the model distinguishes, so a run of
/// three-byte characters can be modelled as two-byte ones when that compresses
/// better.
#[inline]
const fn utf8_position(last: usize, c: usize, clamp: usize) -> usize {
    if c < 128 {
        // The next byte starts a fresh sequence.
        0
    } else if c >= 192 {
        // A lead byte: the next one is a continuation.
        if clamp < 1 { clamp } else { 1 }
    } else if last < 0xE0 {
        // A continuation that completed a two- or three-byte sequence.
        0
    } else if clamp < 2 {
        clamp
    } else {
        2
    }
}

/// Chooses how many UTF-8 position classes to model (`DecideMultiByteStatsLevel`).
///
/// The reference notes that one is better than two even for three-byte text,
/// and drops to zero when there is barely any multi-byte content at all.
fn decide_multi_byte_stats_level(block: &[u8]) -> usize {
    let mut counts = [0usize; UTF8_POSITIONS];
    let mut last_c = 0usize;
    for &byte in block {
        let c = usize::from(byte);
        if let Some(count) = counts.get_mut(utf8_position(last_c, c, 2)) {
            *count = count.saturating_add(1);
        }
        last_c = c;
    }
    // `max_utf8` starts at one and only ever falls, which is what the
    // reference's comment about two compressing worse than one describes.
    let [_, second, third] = counts;
    usize::from(second.saturating_add(third) >= 25)
}

/// A run of `len` bytes from `pos` in a ring buffer addressed through `mask`.
#[derive(Clone, Copy)]
pub(crate) struct RingSpan<'a> {
    /// The ring buffer.
    pub(crate) data: &'a [u8],
    /// Position of the first byte, before masking.
    pub(crate) pos: usize,
    /// Mask applied to every position.
    pub(crate) mask: usize,
    /// Number of bytes in the run.
    pub(crate) len: usize,
}

/// Prices every literal of `span` into `cost`.
///
/// Mirrors `BrotliEstimateBitCostsForLiterals`, choosing between its UTF-8 and
/// its single-histogram model. `cost` must be at least `span.len` long.
pub(crate) fn estimate_bit_costs_for_literals(
    span: RingSpan<'_>,
    arena: &mut LiteralCostArena,
    cost: &mut [f32],
) {
    let RingSpan {
        data,
        pos,
        mask,
        len,
    } = span;
    let LiteralCostArena {
        histogram,
        block,
        log2_tail,
    } = arena;
    let block = contiguous_block(data, pos, mask, len, block);
    let Some(cost) = cost.get_mut(..len) else {
        return;
    };
    // No count exceeds the block length, so a block shorter than the table
    // never reads the tail.
    if len >= LOG2_TABLE.len() && log2_tail.is_none() {
        *log2_tail = build_log2_tail();
    }
    let logs = WindowLog2 {
        tail: log2_tail.as_deref(),
    };
    if is_mostly_utf8(block, 0, usize::MAX, len) {
        estimate_utf8(block, histogram, logs, cost);
    } else {
        estimate_binary(block, histogram, logs, cost);
    }
}

/// Index of byte `c` in the histogram of position class `utf8_pos`.
///
/// `c` is below 256, so this is `256 * utf8_pos + c`.
#[inline]
const fn utf8_slot(utf8_pos: usize, c: usize) -> usize {
    (utf8_pos << 8) | c
}

/// Adds one to `histogram[index]`.
#[inline]
pub(crate) fn bump(histogram: &mut [u32], index: usize) {
    if let Some(count) = histogram.get_mut(index) {
        *count = count.saturating_add(1);
    }
}

/// Takes one from `histogram[index]`.
#[inline]
fn drop_one(histogram: &mut [u32], index: usize) {
    if let Some(count) = histogram.get_mut(index) {
        *count = count.saturating_sub(1);
    }
}

/// The three-histogram model for text (`EstimateBitCostsForLiteralsUTF8`).
///
/// `block` and `cost` are the same length.
fn estimate_utf8(block: &[u8], histogram: &mut [u32], logs: WindowLog2<'_>, cost: &mut [f32]) {
    let len = block.len().min(cost.len());
    let block = head(block, len);
    let cost = head_mut(cost, len);
    let Some(histogram) = histogram.first_chunk_mut::<{ UTF8_POSITIONS * 256 }>() else {
        return;
    };
    let max_utf8 = decide_multi_byte_stats_level(block);
    let window_half = UTF8_WINDOW_HALF;
    let in_window = window_half.min(len);
    let mut in_window_utf8 = [0usize; UTF8_POSITIONS];
    histogram.fill(0);
    // A position before the start reads as zero, as the reference's guards do:
    // the subtraction wraps to an index past the end.
    let byte_at = |index: usize| usize::from(at(block, index));

    {
        // Bootstrap the histograms over the first window.
        let mut last_c = 0usize;
        let mut utf8_pos = 0usize;
        for &byte in head(block, in_window) {
            let c = usize::from(byte);
            bump(histogram, utf8_slot(utf8_pos, c));
            if let Some(count) = in_window_utf8.get_mut(utf8_pos) {
                *count = count.saturating_add(1);
            }
            utf8_pos = utf8_position(last_c, c, max_utf8);
            last_c = c;
        }
    }

    for (index, (&byte, slot)) in block.iter().zip(cost.iter_mut()).enumerate() {
        if let Some(&leaving) = block.get(index.wrapping_sub(window_half)) {
            // Drop the byte leaving the window behind.
            let c = byte_at(index.wrapping_sub(window_half + 1));
            let last_c = byte_at(index.wrapping_sub(window_half + 2));
            let utf8_pos = utf8_position(last_c, c, max_utf8);
            drop_one(histogram, utf8_slot(utf8_pos, usize::from(leaving)));
            if let Some(count) = in_window_utf8.get_mut(utf8_pos) {
                *count = count.saturating_sub(1);
            }
        }
        if let Some(&entering) = block.get(index.saturating_add(window_half)) {
            // Take in the byte entering the window ahead.
            let ahead = index.saturating_add(window_half);
            let c = byte_at(ahead.wrapping_sub(1));
            let last_c = byte_at(ahead.wrapping_sub(2));
            let utf8_pos = utf8_position(last_c, c, max_utf8);
            bump(histogram, utf8_slot(utf8_pos, usize::from(entering)));
            if let Some(count) = in_window_utf8.get_mut(utf8_pos) {
                *count = count.saturating_add(1);
            }
        }
        let c = byte_at(index.wrapping_sub(1));
        let last_c = byte_at(index.wrapping_sub(2));
        let utf8_pos = utf8_position(last_c, c, max_utf8);
        let count = at(histogram, utf8_slot(utf8_pos, usize::from(byte)));
        let histo = u32_to_usize(count.max(1));
        let mut lit_cost = logs.get(at(&in_window_utf8, utf8_pos)) - logs.get(histo);
        lit_cost += UTF8_NUDGE;
        if lit_cost < 1.0 {
            lit_cost *= 0.5;
            lit_cost += 0.5;
        }
        // The reference makes the first bytes dearer; its comment offers the
        // beginning of a file being a statistical anomaly as the reason, and
        // leaves it at that.
        if index < PROLOGUE_LENGTH {
            lit_cost += PROLOGUE_BASE + PROLOGUE_MULTIPLIER * usize_to_f64(index);
        }
        *slot = f64_to_f32(lit_cost);
    }
}

/// The single-histogram model for everything else.
///
/// `block` and `cost` are the same length.
fn estimate_binary(block: &[u8], histogram: &mut [u32], logs: WindowLog2<'_>, cost: &mut [f32]) {
    let len = block.len().min(cost.len());
    let block = head(block, len);
    let cost = head_mut(cost, len);
    let Some(histogram) = histogram.first_chunk_mut::<256>() else {
        return;
    };
    let window_half = BINARY_WINDOW_HALF;
    let mut in_window = window_half.min(len);
    histogram.fill(0);

    for &byte in head(block, in_window) {
        bump(histogram, usize::from(byte));
    }

    for (index, (&byte, slot)) in block.iter().zip(cost.iter_mut()).enumerate() {
        if let Some(&leaving) = block.get(index.wrapping_sub(window_half)) {
            drop_one(histogram, usize::from(leaving));
            in_window = in_window.saturating_sub(1);
        }
        if let Some(&entering) = block.get(index.saturating_add(window_half)) {
            bump(histogram, usize::from(entering));
            in_window = in_window.saturating_add(1);
        }
        let histo = u32_to_usize(at(histogram, usize::from(byte)).max(1));
        let mut lit_cost = logs.get(in_window) - logs.get(histo);
        lit_cost += BINARY_NUDGE;
        if lit_cost < 1.0 {
            lit_cost *= 0.5;
            lit_cost += 0.5;
        }
        *slot = f64_to_f32(lit_cost);
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
