// SPDX-License-Identifier: MIT
//! The compression pipeline: seeds, screening, full effort, verification,
//! selection.
//!
//! 1. Every seed stream is produced (by the reference encoder, or derived
//!    from the stock seed by rewriting its window header) and verified.
//! 2. Seeds whose streams differ at most in the window header (with windows
//!    that both cover the input) are optimized only once.
//! 3. Screening: every distinct seed the plan optimizes runs the level-1
//!    tier. At effort 1 this is all the optimization there is.
//! 4. Full effort: for each seed group up to the effort (see
//!    [`crate::seeds::Seed::group`]), the best screened seed runs the rest of
//!    the tier chain ([`krapfli_opt::tier_chain`]), one tier at a time; every
//!    tier's result is a candidate.
//!
//! Every candidate stream is decoded with [`krapfli::decode`] and compared
//! byte for byte with the input before it can be kept. The winner is the
//! smallest verified candidate, ties broken by seed order, so the result does
//! not depend on the thread count or on scheduling. Since a run at a higher
//! effort repeats every candidate of a lower one (same seeds, same screening,
//! same tiers), it is never larger. Under a time limit the work done depends
//! on timing, so the output is deterministic only without one.

mod optimize;
mod produce;
mod workers;

use crate::EncodeError;
use crate::seeds::{Role, Seed};
use krapfli::{Limits, decode};
use krapfli_opt::Effort;
use krapfli_opt::dict::DictIndex;
use krapfli_opt::parse::MatchTableCache;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Inputs up to this size use a dictionary index built for the data.
const SMALL_INPUT: usize = 64 << 10;

/// Everything a pipeline run needs.
pub struct PipelineConfig<'a> {
    /// The uncompressed data every candidate must decode to.
    pub data: &'a [u8],
    /// The stream being recompressed, if any.
    pub original: Option<&'a [u8]>,
    /// Candidate seeds in priority order (seed 0 is the baseline).
    pub seeds: &'a [Seed],
    /// Effort level and seed handed to the optimizer.
    pub effort: Effort,
    /// Passes of the top tier on each finalist.
    pub iterations: u32,
    /// Worker threads to use.
    pub threads: usize,
    /// Do not start new work after this instant.
    pub deadline: Option<Instant>,
    /// Set to stop like an expired deadline (for example on an interrupt).
    pub cancel: Option<Arc<AtomicBool>>,
    /// Memory budget for decoding during verification.
    pub max_memory_bytes: usize,
    /// Memory budget of one optimizer run (parse graph and match tables).
    pub optimizer_memory: Option<usize>,
    /// Where to publish the current [`Stage`] for a progress display.
    pub stage: Option<&'a AtomicU8>,
}

/// The stage a file is in, for progress displays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Waiting for a worker.
    Queued,
    /// Reading the input.
    Reading,
    /// Producing the baseline seed streams.
    Baselines,
    /// Running the cheapest optimizer tier on every seed.
    Screening,
    /// Running the remaining tiers on the best seeds.
    Optimizing,
    /// Writing the output.
    Writing,
}

impl Stage {
    const ALL: [Self; 6] = [
        Self::Queued,
        Self::Reading,
        Self::Baselines,
        Self::Screening,
        Self::Optimizing,
        Self::Writing,
    ];

    /// The stage as stored in an [`AtomicU8`].
    #[must_use]
    pub fn to_u8(self) -> u8 {
        Self::ALL
            .iter()
            .position(|s| *s == self)
            .and_then(|i| u8::try_from(i).ok())
            .unwrap_or(0)
    }

    /// The stage stored in an [`AtomicU8`] (unknown values read as queued).
    #[must_use]
    pub fn from_u8(n: u8) -> Self {
        Self::ALL
            .get(usize::from(n))
            .copied()
            .unwrap_or(Self::Queued)
    }

    /// A short description.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Queued => "waiting",
            Self::Reading => "reading",
            Self::Baselines => "building baselines",
            Self::Screening => "screening",
            Self::Optimizing => "optimizing",
            Self::Writing => "writing",
        }
    }

    /// Publishes this stage to `cell`, if any.
    pub fn publish(self, cell: Option<&AtomicU8>) {
        if let Some(cell) = cell {
            cell.store(self.to_u8(), Ordering::Relaxed);
        }
    }
}

/// What happened to one seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// A verified candidate was produced.
    Verified,
    /// Not started because the time limit had passed.
    SkippedTimeLimit,
    /// Not produced, for the reason given.
    Skipped(&'static str),
    /// The seed itself failed or did not verify.
    Failed(String),
}

/// The outcome for one seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateReport {
    /// Position in seed order.
    pub index: usize,
    /// Description of the seed.
    pub label: String,
    /// Why the seed is in the plan.
    pub role: Role,
    /// Size of the unmodified seed stream, if it was produced and verified.
    pub seed_bytes: Option<usize>,
    /// Whether the seed stream was derived from the stock seed instead of
    /// running the encoder.
    pub derived: bool,
    /// The earlier seed with the same stream up to the window header, which
    /// was optimized in its place.
    pub duplicate_of: Option<usize>,
    /// Size after screening (the level-1 tier), if it ran.
    pub screened_bytes: Option<usize>,
    /// Whether the seed got the full effort.
    pub finalist: bool,
    /// Size of the best verified stream from this seed.
    pub best_bytes: Option<usize>,
    /// Whether the optimizer beat the seed stream.
    pub optimized: bool,
    /// Time spent on this seed (summed over the stages, so with several
    /// threads the sum can exceed the wall-clock time).
    pub elapsed: Duration,
    /// Final status.
    pub status: Status,
    /// An optimizer failure that was contained (the best stream so far was kept).
    pub note: Option<String>,
}

/// The result of a pipeline run.
#[derive(Debug)]
pub struct PipelineResult {
    /// The winning stream.
    pub best: Vec<u8>,
    /// Index of the winning seed.
    pub winner: usize,
    /// One report per seed, in seed order.
    pub reports: Vec<CandidateReport>,
    /// Whether the time limit (or an interrupt) stopped any work.
    pub time_limit_hit: bool,
}

/// The state of one seed while the pipeline runs.
struct Slot {
    report: CandidateReport,
    /// The verified seed stream.
    raw: Option<Vec<u8>>,
    /// The smallest verified stream so far (when smaller than `raw`).
    best: Option<Vec<u8>>,
}

impl Slot {
    fn new(index: usize, seed: &Seed) -> Self {
        Self {
            report: CandidateReport {
                index,
                label: seed.label.clone(),
                role: seed.role,
                seed_bytes: None,
                derived: false,
                duplicate_of: None,
                screened_bytes: None,
                finalist: false,
                best_bytes: None,
                optimized: false,
                elapsed: Duration::ZERO,
                status: Status::Verified,
                note: None,
            },
            raw: None,
            best: None,
        }
    }

    /// Size of the smallest verified stream of this seed.
    fn best_len(&self) -> Option<usize> {
        self.best.as_ref().or(self.raw.as_ref()).map(Vec::len)
    }

    /// Keeps `bytes` if smaller than everything so far.
    fn offer(&mut self, bytes: Vec<u8>) {
        if self.best_len().is_none_or(|n| bytes.len() < n) {
            self.best = Some(bytes);
        }
    }
}

/// Shared run state: the stop flag of the time limit and the dictionary index.
struct Run<'a> {
    cfg: &'a PipelineConfig<'a>,
    hit: AtomicBool,
    /// Threads each optimizer call of the current batch may use.
    inner: AtomicU32,
    dict: Option<Arc<DictIndex>>,
    /// Match tables shared by all optimizer calls of the run.
    tables: Arc<MatchTableCache>,
}

impl Run<'_> {
    fn expired(&self) -> bool {
        let late = self.cfg.deadline.is_some_and(|d| Instant::now() >= d);
        let cancelled = self
            .cfg
            .cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        if late || cancelled {
            self.hit.store(true, Ordering::Relaxed);
        }
        late || cancelled
    }

    fn limits(&self) -> Limits {
        Limits {
            max_output_bytes: self.cfg.data.len(),
            max_memory_bytes: self.cfg.max_memory_bytes,
        }
    }

    /// Decodes `bytes` and requires the exact input.
    fn verify(&self, bytes: &[u8]) -> Result<(), String> {
        match decode(bytes, &self.limits()) {
            Ok(out) if out == self.cfg.data => Ok(()),
            Ok(_) => Err("decoded bytes differ from the input".to_string()),
            Err(e) => Err(format!("does not decode: {e}")),
        }
    }

    fn optimizer_options(&self) -> krapfli_opt::Options {
        krapfli_opt::Options {
            deadline: self.cfg.deadline,
            cancel: self.cfg.cancel.clone(),
            memory_bytes: self.cfg.optimizer_memory,
            single_tier: true,
            dict: self.dict.clone(),
            match_tables: Some(Arc::clone(&self.tables)),
            threads: self.inner.load(Ordering::Relaxed),
        }
    }

    /// Records that the next batch runs `jobs` optimizer calls at once, so
    /// each may use its share of the configured threads.
    fn share_threads(&self, jobs: usize) {
        let outer = self.cfg.threads.clamp(1, jobs.max(1));
        let share = self.cfg.threads.checked_div(outer).unwrap_or(1).max(1);
        self.inner
            .store(u32::try_from(share).unwrap_or(1), Ordering::Relaxed);
    }
}

/// Optimizer passes on each finalist that an effort level implies.
#[must_use]
pub const fn default_iterations(effort: u32) -> u32 {
    match effort {
        0..=99 => 1,
        100..=999 => 2,
        _ => 4,
    }
}

/// Runs the pipeline and returns the smallest verified stream.
///
/// # Errors
///
/// Returns [`EncodeError::NoCandidate`] if nothing verified, or
/// [`EncodeError::Worker`] if threads could not be started or one panicked.
pub fn run(cfg: &PipelineConfig<'_>) -> Result<PipelineResult, EncodeError> {
    // For small inputs an index of only the dictionary words that can occur
    // in the data is much cheaper to build than the full one (same matches).
    let dict = if cfg.data.len() <= SMALL_INPUT {
        DictIndex::for_data(cfg.data).ok().map(Arc::new)
    } else {
        None
    };
    let run = Run {
        cfg,
        hit: AtomicBool::new(false),
        inner: AtomicU32::new(1),
        dict,
        tables: Arc::default(),
    };
    let mut slots: Vec<Slot> = cfg
        .seeds
        .iter()
        .enumerate()
        .map(|(i, s)| Slot::new(i, s))
        .collect();
    Stage::Baselines.publish(cfg.stage);
    produce::produce_all(&run, &mut slots)?;
    produce::dedupe(&run, &mut slots);
    Stage::Screening.publish(cfg.stage);
    let kept = optimize::screen(&run, &mut slots)?;
    Stage::Optimizing.publish(cfg.stage);
    optimize::full_effort(&run, &mut slots, kept)?;
    finish(slots, run.hit.load(Ordering::Relaxed))
}

fn finish(slots: Vec<Slot>, time_limit_hit: bool) -> Result<PipelineResult, EncodeError> {
    let mut winner: Option<(usize, usize)> = None;
    for (i, slot) in slots.iter().enumerate() {
        if let Some(len) = slot.best_len()
            && winner.is_none_or(|w| (len, i) < w)
        {
            winner = Some((len, i));
        }
    }
    let (_, index) = winner.ok_or(EncodeError::NoCandidate)?;
    let mut reports = Vec::new();
    let mut best = None;
    for (i, mut slot) in slots.into_iter().enumerate() {
        slot.report.best_bytes = slot.best_len();
        slot.report.optimized = slot.best.is_some();
        if i == index {
            best = slot.best.or(slot.raw);
        }
        reports.push(slot.report);
    }
    Ok(PipelineResult {
        best: best.ok_or(EncodeError::NoCandidate)?,
        winner: index,
        reports,
        time_limit_hit,
    })
}

#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests;
