// SPDX-License-Identifier: MIT
//! Optimal LZ77 re-parsing of a meta-block under its own statistics.
//!
//! [`reparse`] replaces the commands and literals of a valid meta-block by the
//! cheapest parse found by a forward dynamic program over output positions,
//! priced by a cost model taken from the meta-block itself:
//!
//! - literals cost what they cost in the literal tree selected by the block
//!   type in effect at their position and their literal context;
//! - commands cost their symbol in the tree of the command block type in effect
//!   where the command starts, plus exact insert and copy extra bits;
//! - distances cost their symbol in the tree selected by the distance block type
//!   and distance context, plus exact extra bits under the meta-block's own
//!   distance parameters.
//!
//! The candidate commands at each copy position are the exact Pareto frontier
//! of matches from a [`MatchTable`] (for every length, the cheapest of the
//! distances that reach it), all 16 short distance codes of each candidate
//! start's distance cache (including the implicit last distance), static
//! dictionary references from an optional [`DictMatcher`], and the dictionary
//! references of the seed parse. Command starts come from a queue of the best
//! `starts` positions (as in the C encoder's Zopfli parser), and every position
//! keeps up to `labels` arrivals with distinct distance caches.
//!
//! After parsing, block splits are translated by position (each new symbol
//! takes the block type that was in effect at its position), unused block types
//! are dropped, and the exact serialized cost decides whether the new parse is
//! kept. The input is left untouched unless the exact cost drops.

mod assemble;
mod cand;
mod codes;
mod diag;
mod dp;
mod frontier;
mod graph;
mod layout;
mod model;
mod rebase;
mod stream;
mod tables;
#[cfg(test)]
mod tests;
mod verify;

pub use diag::{Predicted, predict};
pub use model::CostMode;
pub use rebase::rebase_start_cache;
pub use stream::reparse_stream;
pub use tables::{DEFAULT_CACHE_BYTES, MatchTableCache};

use crate::types::{Effort, Error, Outcome};
pub(crate) use codes::reproduces;
use krapfli::ir::CompressedMetaBlock;
use krapfli::{MetaBlockEnv, SerializeOptions, meta_block_cost};
use krapfli_lz::{Config, MatchTable, MatchWindow};
use layout::{Layout, dictionary_refs, output_len, window_max};

/// A static dictionary reference that reproduces the input at a position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DictMatch {
    /// Number of input bytes the reference produces (its transformed length).
    pub len: u32,
    /// Dictionary word length (4..=24), coded as the command's copy length.
    pub copy_len: u32,
    /// Word index plus `transform_id << size_bits(copy_len)`. The stream
    /// distance is `max_backward_distance(pos) + 1 + word_offset`.
    pub word_offset: u32,
}

/// A source of static dictionary candidates.
pub trait DictMatcher {
    /// Appends to `out` dictionary references whose output equals
    /// `data[pos..pos + m.len]`. `data` ends at the end of the meta-block.
    /// References that do not reproduce the data are ignored by the parser.
    fn matches_at(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>);

    /// As [`Self::matches_at`], but may leave out references that do not
    /// reproduce the data; returns true when every appended reference does
    /// (the parser then does not check them again). The default appends what
    /// [`Self::matches_at`] appends and returns false.
    fn checked_matches_at(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>) -> bool {
        self.matches_at(data, pos, out);
        false
    }
}

/// Inputs of [`reparse`] besides the meta-block.
#[derive(Clone, Copy)]
pub struct ParseInputs<'a> {
    /// Distance cache at the start of the meta-block (from
    /// [`krapfli::interpret::execute`] traces).
    pub start_cache: [u32; 4],
    /// Match frontiers for the meta-block's absolute positions; see
    /// [`build_match_table`]. Reused across calls.
    pub matches: &'a MatchTable,
    /// Optional static dictionary candidates.
    pub dict: Option<&'a dyn DictMatcher>,
}

/// Where [`reparse_sourced`] reads match frontiers.
#[derive(Debug, Clone, Copy)]
pub enum MatchSource<'a> {
    /// A table covering the meta-block (see [`build_match_table`]), reused
    /// across calls.
    Table(&'a MatchTable),
    /// A match finder with this configuration (its distance clamped to the
    /// window), run again by every parse through a sliding window, so memory
    /// stays bounded by the segment size instead of the meta-block size.
    Finder(Config),
}

/// Inputs of [`reparse_sourced`] besides the meta-block.
#[derive(Clone, Copy)]
pub struct SourcedInputs<'a> {
    /// Distance cache at the start of the meta-block.
    pub start_cache: [u32; 4],
    /// Where match frontiers come from.
    pub matches: MatchSource<'a>,
    /// Optional static dictionary candidates.
    pub dict: Option<&'a dyn DictMatcher>,
}

/// Parser settings. [`ParseConfig::from_effort`] picks them from an effort level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParseConfig {
    /// Command starts kept in the start queue.
    pub starts: usize,
    /// Arrivals with distinct distance caches kept per position.
    pub labels: usize,
    /// Parses per call; each later parse is priced by the previous parse's
    /// own statistics. The best by exact cost is kept.
    pub iterations: u32,
    /// Copies are priced at every length up to this, beyond only at full length.
    pub length_cap: u32,
    /// After a copy longer than this, positions it covers start no copies.
    pub skip_len: u32,
    /// How symbol costs are derived from symbol counts.
    pub cost_mode: CostMode,
    /// Extra bits charged to a symbol not used by the current statistics.
    pub missing_penalty: f64,
    /// Memory budget in bytes of the parse graph; `labels` is lowered (to at
    /// least 1) so that `(segment + segment / 8 + 1) * labels` labels of 32
    /// bytes fit.
    pub label_memory: usize,
    /// Seed and relative size of a deterministic perturbation of the symbol
    /// costs of the first parse (`None`: exact statistics). A perturbed parse
    /// explores another local optimum; it is still kept only if its exact
    /// cost is lower.
    pub perturb: Option<(u64, f64)>,
    /// Positions per parse segment (0: the whole meta-block). The parse runs
    /// in segments of this many positions plus one eighth of lookahead, so its
    /// memory is bounded by the segment size; decisions near a segment end
    /// see at least the lookahead.
    pub segment: usize,
}

impl ParseConfig {
    /// Settings for an effort level. Level 1 spends its budget on starts and
    /// labels (8 and 2): on the dev sample that beat more iterations, a
    /// larger length cap, and a deeper match search at equal CPU time.
    #[must_use]
    pub fn from_effort(effort: &Effort) -> Self {
        let (starts, labels, iterations, length_cap) = match effort.level {
            0 => (4, 1, 1, 150),
            1 => (8, 2, 1, 150),
            2..=10 => (8, 4, 2, 325),
            11..=100 => (16, 8, 2, 1000),
            _ => (32, 16, 3, 4096),
        };
        Self {
            starts,
            labels,
            iterations,
            length_cap,
            skip_len: length_cap.max(4096),
            cost_mode: CostMode::Shannon,
            missing_penalty: 2.0,
            label_memory: DEFAULT_LABEL_MEMORY,
            perturb: None,
            segment: DEFAULT_SEGMENT,
        }
    }
}

/// Default memory budget of the parse graph: 1 GiB.
pub const DEFAULT_LABEL_MEMORY: usize = 1 << 30;

/// Default positions per parse segment: 64 KiB (about 15 MiB of parse
/// memory at one label per position; 16 KiB segments already give the same
/// parses as whole meta-blocks on the dev sample).
pub const DEFAULT_SEGMENT: usize = 1 << 16;

/// Output length of a compressed meta-block (dictionary references count
/// their transformed length).
///
/// # Errors
/// [`Error::InvariantViolated`] for an invalid dictionary reference.
pub fn meta_block_len(mb: &CompressedMetaBlock, env: &MetaBlockEnv<'_>) -> Result<usize, Error> {
    output_len(mb, env, window_max(env.window_bits)?)
}

/// Builds the match table [`reparse`] expects for a meta-block of `len` bytes
/// starting at `env.start`, with `config.max_distance` clamped to the window.
///
/// # Errors
/// Match finder errors, or [`Error::InvariantViolated`] if the meta-block is
/// outside `env.data`.
pub fn build_match_table(
    env: &MetaBlockEnv<'_>,
    len: usize,
    config: Config,
) -> Result<MatchTable, Error> {
    let (data, config) = table_inputs(env, len, config)?;
    let end = env.start.saturating_add(len);
    Ok(MatchTable::build(data, env.start..end, config)?)
}

/// [`build_match_table`] that gives up (`Ok(None)`) as soon as the table
/// would hold more than `max_matches` matches.
///
/// # Errors
/// As [`build_match_table`].
pub(crate) fn build_match_table_capped(
    env: &MetaBlockEnv<'_>,
    len: usize,
    config: Config,
    max_matches: usize,
) -> Result<Option<MatchTable>, Error> {
    let (data, config) = table_inputs(env, len, config)?;
    let end = env.start.saturating_add(len);
    Ok(MatchTable::build_capped(
        data,
        env.start..end,
        config,
        max_matches,
    )?)
}

/// [`build_match_table`] through `cache` (the same table, built once while
/// the cache holds it).
///
/// # Errors
/// As [`build_match_table`].
pub fn cached_match_table(
    cache: &MatchTableCache,
    env: &MetaBlockEnv<'_>,
    len: usize,
    config: Config,
) -> Result<std::sync::Arc<MatchTable>, Error> {
    let (data, config) = table_inputs(env, len, config)?;
    cache.get(data, env.start..env.start.saturating_add(len), config)
}

/// The data and the configuration [`build_match_table`] passes to
/// [`MatchTable::build`].
fn table_inputs<'d>(
    env: &MetaBlockEnv<'d>,
    len: usize,
    config: Config,
) -> Result<(&'d [u8], Config), Error> {
    let end = env.start.saturating_add(len);
    let data = env
        .data
        .get(..end)
        .ok_or(Error::InvariantViolated("meta-block outside the data"))?;
    let window = usize::try_from(window_max(env.window_bits)?).unwrap_or(usize::MAX);
    let config = Config {
        max_distance: config.max_distance.min(window),
        ..config
    };
    Ok((data, config))
}

/// Checks that `mb` decodes to its bytes in `env.data` from the distance cache
/// `start_cache`, and returns the distance cache after it.
///
/// # Errors
/// [`Error::InvariantViolated`] if it does not reproduce the data.
pub fn end_cache(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    start_cache: [u32; 4],
) -> Result<[u32; 4], Error> {
    let n = meta_block_len(mb, env)?;
    verify::replay(mb, env, n, start_cache)
}

/// Re-parses `mb` with settings from `effort`; see [`reparse_with`].
///
/// # Errors
/// As [`reparse_with`].
pub fn reparse(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
    extra: &ParseInputs<'_>,
) -> Result<Outcome, Error> {
    reparse_with(mb, env, &ParseConfig::from_effort(effort), extra)
}

/// Replaces the parse of `mb` by the cheapest parse found under its own
/// statistics, if that lowers the exact cost (with [`ParseConfig::perturb`],
/// even if it does not: the caller compares).
///
/// The meta-block covers `env.data[env.start..env.start + len]` where `len`
/// is [`meta_block_len`]. On success the new meta-block decodes to the same
/// bytes from `extra.start_cache`, `codes` is `None`, and its exact cost (with
/// `keep_codes: false`) is `bits_after < bits_before`; otherwise `mb` is not
/// modified and `bits_after == bits_before`. The distance cache at the end of
/// the meta-block may change; see [`rebase_start_cache`] for the next one.
///
/// # Errors
/// Core errors for an invalid meta-block, [`Error::AllocationFailed`], or
/// [`Error::InvariantViolated`] on an internal bug (with `mb` unchanged).
pub fn reparse_with(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    cfg: &ParseConfig,
    extra: &ParseInputs<'_>,
) -> Result<Outcome, Error> {
    let sourced = SourcedInputs {
        start_cache: extra.start_cache,
        matches: MatchSource::Table(extra.matches),
        dict: extra.dict,
    };
    reparse_sourced(mb, env, cfg, &sourced)
}

/// [`reparse_with`] with match frontiers from any [`MatchSource`].
///
/// # Errors
/// As [`reparse_with`], plus match finder errors for [`MatchSource::Finder`].
pub fn reparse_sourced(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    cfg: &ParseConfig,
    extra: &SourcedInputs<'_>,
) -> Result<Outcome, Error> {
    let opts = SerializeOptions {
        keep_codes: false,
        ..SerializeOptions::default()
    };
    let before = meta_block_cost(mb, env, &opts)?.total();
    reparse_from(mb, env, cfg, extra, before)
}

/// [`reparse_sourced`] given `before`, the exact cost of `mb` with
/// `keep_codes: false` (what [`reparse_sourced`] would compute first). The
/// returned `bits_after` is the same cost of `mb` on return.
///
/// # Errors
/// As [`reparse_sourced`].
pub(crate) fn reparse_from(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    cfg: &ParseConfig,
    extra: &SourcedInputs<'_>,
    before: u64,
) -> Result<Outcome, Error> {
    let unchanged = Outcome {
        bits_before: before,
        bits_after: before,
    };
    let lay = Layout::of(mb, env)?;
    if lay.n == 0 {
        return Ok(unchanged);
    }
    let best = search(mb, env, cfg, extra, &lay)?;
    let forced = cfg.perturb.is_some();
    match best {
        Some((bits, cand)) if bits < before || forced => {
            *mb = cand;
            Ok(Outcome {
                bits_before: before,
                bits_after: bits,
            })
        }
        _ => Ok(unchanged),
    }
}

/// Bytes of one label of the parse graph.
pub(crate) const LABEL_BYTES: usize = core::mem::size_of::<graph::Label>();

/// Positions of one parse segment of a meta-block of `n` bytes, with its
/// lookahead (the whole meta-block without segments).
pub(crate) fn segment_span(cfg: &ParseConfig, n: usize) -> usize {
    if cfg.segment == 0 {
        n
    } else {
        n.min(cfg.segment.saturating_add(cfg.segment / 8))
    }
}

/// The number of labels per position that fits the memory budget.
fn labels_within(cfg: &ParseConfig, n: usize) -> usize {
    let span = segment_span(cfg, n);
    let per_position = span.saturating_add(1).saturating_mul(LABEL_BYTES);
    let fit = cfg
        .label_memory
        .checked_div(per_position)
        .unwrap_or(usize::MAX);
    cfg.labels.min(fit).max(1)
}

/// Runs the configured parses; returns the cheapest result by exact cost.
fn search(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    cfg: &ParseConfig,
    extra: &SourcedInputs<'_>,
    lay: &Layout,
) -> Result<Option<(u64, CompressedMetaBlock)>, Error> {
    let opts = SerializeOptions {
        keep_codes: false,
        ..SerializeOptions::default()
    };
    let bytes = env
        .data
        .get(env.start..env.start.saturating_add(lay.n))
        .ok_or(Error::InvariantViolated("meta-block outside the data"))?;
    let seed_dict = dictionary_refs(mb, env)?;
    let model_opts = model::ModelOptions {
        mode: cfg.cost_mode,
        missing_penalty: cfg.missing_penalty,
        perturb: cfg.perturb,
    };
    let params = dp::DpParams {
        starts: cfg.starts.max(1),
        labels: labels_within(cfg, lay.n),
        length_cap: cfg.length_cap.max(2),
        skip_len: cfg.skip_len.max(cfg.length_cap),
        segment: cfg.segment,
    };
    let mut best: Option<(u64, CompressedMetaBlock)> = None;
    let mut source: Option<(CompressedMetaBlock, Layout)> = None;
    let iterations = cfg.iterations.max(1);
    for iteration in 1..=iterations {
        // Each parse reads block types and context maps from the meta-block
        // its model comes from, so types renumbered by an earlier parse stay
        // consistent.
        let (src, src_lay) = source.as_ref().map_or((mb, lay), |(m, l)| (m, l));
        let round_opts = model::ModelOptions {
            perturb: model_opts.perturb.filter(|_| iteration == 1),
            ..model_opts
        };
        let cost_model = model::CostModel::build(src, env, round_opts)?;
        let inp = dp::DpInput {
            env: *env,
            lay: src_lay,
            model: &cost_model,
            dict: extra.dict,
            seed_dict: &seed_dict,
            start_cache: extra.start_cache,
            params,
        };
        let mut frontiers = frontiers(env, lay.n, extra.matches)?;
        let plan = dp::run(&inp, &mut frontiers)?;
        drop(frontiers);
        let cand = assemble::assemble(src, src_lay, bytes, &plan)?;
        verify::replay(&cand, env, lay.n, extra.start_cache)?;
        let bits = meta_block_cost(&cand, env, &opts)?.total();
        if iteration == iterations {
            if best.as_ref().is_none_or(|(b, _)| bits < *b) {
                best = Some((bits, cand));
            }
            break;
        }
        if best.as_ref().is_none_or(|(b, _)| bits < *b) {
            best = Some((bits, cand.clone()));
        }
        let cand_lay = Layout::of(&cand, env)?;
        source = Some((cand, cand_lay));
    }
    Ok(best)
}

/// The frontier source of one parse of the meta-block of `len` bytes at `env.start`.
fn frontiers<'a>(
    env: &MetaBlockEnv<'a>,
    len: usize,
    matches: MatchSource<'a>,
) -> Result<frontier::Frontiers<'a>, Error> {
    match matches {
        MatchSource::Table(t) => Ok(frontier::Frontiers::Table(t)),
        MatchSource::Finder(config) => {
            let end = env.start.saturating_add(len);
            let data = env
                .data
                .get(..end)
                .ok_or(Error::InvariantViolated("meta-block outside the data"))?;
            let window = usize::try_from(window_max(env.window_bits)?).unwrap_or(usize::MAX);
            let config = Config {
                max_distance: config.max_distance.min(window),
                ..config
            };
            Ok(frontier::Frontiers::Window(Box::new(MatchWindow::new(
                data, env.start, config,
            )?)))
        }
    }
}
