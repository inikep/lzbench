// SPDX-License-Identifier: MIT
//! Time and memory limits checked while the optimizers run.
//!
//! # Memory accounting
//!
//! A memory budget ([`Options::memory_bytes`]) bounds the heap memory of one
//! optimizer run. Every charge is computed with checked arithmetic from sizes
//! known before the structures are allocated, and is taken in this order:
//!
//! 1. The run: [`RUN_BYTES_PER_BYTE`] per input byte (the decoded copy of the
//!    data checked at the start, the stream copies kept between tiers).
//! 2. Each meta-block of `len` bytes ([`Budget::plan_block`]):
//!    - the working set of the parse and entropy stages besides the match
//!      source and the parse graph: [`work_per_byte`] of the effort level per
//!      byte, measured on the worst case (a run of one byte value, whose
//!      parses hand the entropy stage one literal per byte) at one entropy
//!      thread;
//!    - the match source: a table kept for all parses
//!      ([`TABLE_BYTES_PER_BYTE`], only within half of what remains, and
//!      built with a cap on its matches so that data with more matches than
//!      estimated falls back to the finder), or the sliding finder
//!      ([`FINDER_BYTES_PER_BYTE`] per byte it indexes plus
//!      [`WINDOW_BYTES_PER_POSITION`] per position of a parse segment);
//!    - the parse graph and literal costs of one segment: what remains, which
//!      lowers the labels per position.
//!
//!    When even one label per position does not fit, the meta-block is kept as
//!    it is: the run degrades, it never aborts.
//! 3. The structure stage runs only when the working set of one meta-block
//!    as large as the whole input fits (it merges meta-blocks).
//! 4. Entropy worker threads beyond the first cost
//!    [`ENTROPY_THREAD_BYTES_PER_BYTE`] per input byte each; threads that do
//!    not fit are not started ([`Budget::entropy_threads`]). The output does
//!    not depend on the thread count.
//!
//! Every decision depends only on the budget, the sizes, and the effort level,
//! so the output under a budget is deterministic. Without a budget nothing is
//! charged and the built-in defaults apply (as before budgets existed).
//!
//! Not charged here: the caller's own buffers (the input, seed streams, the
//! reference encoder, verification; see the command line tool's accounting)
//! and allocator overhead. The coefficients are upper estimates measured with
//! a counting allocator (`tests/memory_budget.rs` checks that the peak stays
//! within the budget plus [`MEMORY_SLACK`]).

use crate::parse::{DEFAULT_LABEL_MEMORY, LABEL_BYTES, ParseConfig, segment_span};
use crate::types::Options;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Largest meta-block (in bytes) whose match table is built once and kept for
/// all its parses (about 50 bytes per byte) when no memory budget is given.
/// Larger meta-blocks run the match finder again for every parse through a
/// sliding window, which keeps memory bounded by the parse segment size.
const TABLE_LIMIT: usize = 1 << 20;

/// Match table bytes per meta-block byte charged for a kept table (offsets
/// plus about 7 matches per position); the table is built with a cap of
/// this many bytes of matches.
pub(crate) const TABLE_BYTES_PER_BYTE: usize = 64;

/// The part of [`TABLE_BYTES_PER_BYTE`] for matches (the rest is the
/// 4-byte offset of every position).
const TABLE_MATCH_BYTES_PER_BYTE: usize = 60;

/// Bytes per input byte of the run itself.
pub(crate) const RUN_BYTES_PER_BYTE: usize = 6;

/// Bytes of the sliding match finder per byte it indexes (its binary tree
/// takes 8).
pub(crate) const FINDER_BYTES_PER_BYTE: usize = 8;

/// Fixed bytes of a match finder (the root table and the search path).
pub(crate) const FINDER_FIXED_BYTES: usize = 1 << 20;

/// Bytes of the sliding finder's stored frontiers per position of a parse
/// segment (an offset plus 8 matches of 8 bytes).
pub(crate) const WINDOW_BYTES_PER_POSITION: usize = 68;

/// Parse graph bytes per position and label besides the labels themselves:
/// the worst label cost and the literal cost sums, 8 bytes each.
const GRAPH_BYTES_PER_POSITION: usize = 16;

/// Bytes per input byte of every entropy worker thread beyond the first.
pub(crate) const ENTROPY_THREAD_BYTES_PER_BYTE: usize = 16;

/// What the measured peak may exceed the budget by: fixed-size tables (the
/// cost model, the dictionary index) and small per-call buffers.
pub const MEMORY_SLACK: usize = 16 << 20;

/// Working set bytes per meta-block byte of one optimization of a meta-block
/// at effort `level`, besides the match source and the parse graph. Measured
/// peaks of whole runs (run, finder, and work together) on 4 MiB inputs, the
/// worst of a run of zeros, random nibbles, words, and text: 16 bytes per
/// byte at level 1, 35 at 5, 62 at 10, and 99 at 100; each charge here is
/// at least a quarter above. Levels above 100 were not measured at this size
/// and get a wider margin.
#[must_use]
pub(crate) const fn work_per_byte(level: u32) -> usize {
    match level {
        0..=1 => 12,
        2..=5 => 32,
        6..=10 => 64,
        11..=100 => 110,
        _ => 160,
    }
}

/// The memory budget under which an optimizer run over `data_len` bytes at
/// effort `level` works as without one: the charges of the module
/// documentation for a meta-block as large as the input, a kept match table
/// with room for it (twice its size), and the configured labels per
/// position. A larger budget changes nothing. Saturates at `usize::MAX`.
#[must_use]
pub fn memory_need(data_len: usize, level: u32) -> usize {
    let tier = crate::tier::of(level);
    let config = ParseConfig::from_effort(&crate::tier::at(
        &crate::Effort { level, seed: 0 },
        tier.parse_level,
    ));
    let span = segment_span(&config, data_len);
    let per_byte = RUN_BYTES_PER_BYTE
        .saturating_add(work_per_byte(level))
        .saturating_add(FINDER_BYTES_PER_BYTE);
    let table = data_len
        .min(TABLE_LIMIT)
        .saturating_mul(TABLE_BYTES_PER_BYTE.saturating_mul(2));
    let per_position = WINDOW_BYTES_PER_POSITION.saturating_add(GRAPH_BYTES_PER_POSITION);
    let labels = span
        .saturating_add(1)
        .saturating_mul(LABEL_BYTES)
        .saturating_mul(config.labels);
    data_len
        .saturating_mul(per_byte)
        .saturating_add(FINDER_FIXED_BYTES)
        .saturating_add(table)
        .saturating_add(span.saturating_mul(per_position))
        .saturating_add(labels)
}

/// How one meta-block is optimized under the budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockPlan {
    /// Keep a match table for all parses, with at most this many matches
    /// (`None`: run the sliding finder for every parse).
    pub(crate) table: Option<usize>,
    /// Memory budget of the parse graph (see `ParseConfig::label_memory`).
    pub(crate) label_memory: usize,
}

/// Sizes of a meta-block that [`Budget::plan_block`] charges for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockSize {
    /// Bytes of the meta-block.
    pub(crate) len: usize,
    /// Bytes the sliding finder indexes (history within the window plus the
    /// meta-block).
    pub(crate) indexed: usize,
    /// Bytes of the whole input.
    pub(crate) data_len: usize,
    /// Positions of one parse segment (with its lookahead).
    pub(crate) span: usize,
    /// Bytes of one parse label.
    pub(crate) label_bytes: usize,
    /// Labels per position the parser is configured for.
    pub(crate) labels: usize,
}

/// The limits of one run and whether they stopped it, and the dictionary
/// index the caller chose.
#[derive(Debug)]
pub(crate) struct Budget {
    deadline: Option<Instant>,
    cancel: Option<std::sync::Arc<AtomicBool>>,
    memory: Option<usize>,
    stopped: AtomicBool,
    pub(crate) dict: Option<std::sync::Arc<crate::dict::DictIndex>>,
    /// Match tables shared with other runs on the same data.
    pub(crate) tables: Option<std::sync::Arc<crate::parse::MatchTableCache>>,
}

impl Budget {
    /// The limits of `options`.
    pub(crate) fn new(options: &Options) -> Self {
        Self {
            deadline: options.deadline,
            cancel: options.cancel.clone(),
            memory: options.memory_bytes,
            stopped: AtomicBool::new(false),
            dict: options.dict.clone(),
            tables: options.match_tables.clone(),
        }
    }

    /// No limits.
    pub(crate) fn unlimited() -> Self {
        Self::new(&Options::default())
    }

    /// Whether new work must not start; remembers a stop.
    pub(crate) fn expired(&self) -> bool {
        if self.stopped.load(Ordering::Relaxed) {
            return true;
        }
        let late = self.deadline.is_some_and(|d| Instant::now() >= d);
        let cancelled = self
            .cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        if late || cancelled {
            self.stopped.store(true, Ordering::Relaxed);
        }
        late || cancelled
    }

    /// Whether a limit stopped any work.
    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    /// Whether no memory budget is given.
    pub(crate) fn memory_free(&self) -> bool {
        self.memory.is_none()
    }

    /// Whether a meta-block of `len` bytes keeps the dictionary references
    /// of all its positions: within the match table's size limit and without
    /// a memory budget (the references are not counted against one).
    pub(crate) fn keeps_dict_table(&self, len: usize) -> bool {
        len <= TABLE_LIMIT && self.memory.is_none()
    }

    /// The budget left for meta-blocks once the run over `data_len` bytes
    /// is charged (`None` without a budget; 0 when the run does not fit).
    fn after_run(&self, data_len: usize) -> Option<usize> {
        let m = self.memory?;
        Some(
            data_len
                .checked_mul(RUN_BYTES_PER_BYTE)
                .and_then(|run| m.checked_sub(run))
                .unwrap_or(0),
        )
    }

    /// Whether the working set of one meta-block as large as the input fits
    /// (always without a budget): the condition of the structure stage.
    pub(crate) fn fits_whole(&self, data_len: usize, level: u32) -> bool {
        match self.after_run(data_len) {
            None => true,
            Some(left) => data_len
                .checked_mul(work_per_byte(level))
                .is_some_and(|work| work <= left),
        }
    }

    /// Entropy worker threads to use out of `wanted` (at least 1): as many
    /// as fit in what the plan of the largest meta-block, `whole`, leaves
    /// unused. Plans never depend on the thread count, so neither does the
    /// output.
    pub(crate) fn entropy_threads(&self, wanted: usize, whole: &BlockSize, level: u32) -> usize {
        let Some(left) = self.after_run(whole.data_len) else {
            return wanted.max(1);
        };
        let spare = charge(left, whole, level).and_then(|(_, used)| left.checked_sub(used));
        let per_thread = whole.len.saturating_mul(ENTROPY_THREAD_BYTES_PER_BYTE);
        let extra = spare.map_or(0, |s| s.checked_div(per_thread).unwrap_or(usize::MAX));
        wanted.min(extra.saturating_add(1)).max(1)
    }

    /// How a meta-block of `size` is optimized at effort `level`, or `None`
    /// when not even the smallest parse fits the budget (the meta-block is
    /// then kept as it is). Without a budget: the built-in defaults.
    pub(crate) fn plan_block(&self, size: &BlockSize, level: u32) -> Option<BlockPlan> {
        let Some(left) = self.after_run(size.data_len) else {
            return Some(BlockPlan {
                table: (size.len <= TABLE_LIMIT).then_some(usize::MAX),
                label_memory: DEFAULT_LABEL_MEMORY,
            });
        };
        charge(left, size, level).map(|(plan, _)| plan)
    }
}

/// The plan of a meta-block of `size` at effort `level` within `left`
/// bytes, and the bytes it charges (the parse graph at the configured
/// labels, or fewer when they do not fit).
fn charge(left: usize, size: &BlockSize, level: u32) -> Option<(BlockPlan, usize)> {
    let work = size.len.checked_mul(work_per_byte(level))?;
    let rest = left.checked_sub(work)?;
    let table_bytes = size.len.checked_mul(TABLE_BYTES_PER_BYTE)?;
    let keep_table = size.len <= TABLE_LIMIT && table_bytes <= rest / 2;
    let source = if keep_table {
        table_bytes
    } else {
        window_bytes(size)?
    };
    let fixed = size.span.checked_mul(GRAPH_BYTES_PER_POSITION)?;
    let label_memory = rest
        .checked_sub(source)?
        .checked_sub(fixed)?
        .min(DEFAULT_LABEL_MEMORY);
    let one_label = size.span.checked_add(1)?.checked_mul(size.label_bytes)?;
    if label_memory < one_label {
        return None;
    }
    let labels = one_label
        .saturating_mul(size.labels.max(1))
        .min(label_memory);
    let used = work
        .checked_add(source)?
        .checked_add(fixed)?
        .checked_add(labels)?;
    let matches = size.len.checked_mul(TABLE_MATCH_BYTES_PER_BYTE)? / 8;
    let plan = BlockPlan {
        table: keep_table.then_some(matches),
        label_memory,
    };
    Some((plan, used))
}

/// Bytes of the sliding finder of a meta-block of `size`.
fn window_bytes(size: &BlockSize) -> Option<usize> {
    size.indexed
        .checked_mul(FINDER_BYTES_PER_BYTE)?
        .checked_add(FINDER_FIXED_BYTES)?
        .checked_add(size.span.checked_mul(WINDOW_BYTES_PER_POSITION)?)
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
