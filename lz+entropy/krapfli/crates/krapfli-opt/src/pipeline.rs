// SPDX-License-Identifier: MIT
//! The top-level optimization pipeline.
//!
//! Every compressed meta-block is optimized in stream order by alternating the
//! optimal parser ([`crate::parse`]) and the entropy-stage optimizer
//! ([`crate::entropy`]) until a round brings no exact gain or the round budget
//! of the effort tier is spent, with perturbation restarts at some tiers.
//! The meta-block structure stage ([`crate::meta`]) runs last in the tiers
//! that have it. A run at a level goes through the lower tiers first, each
//! starting from the previous result (see [`crate::tier`]); this replaced a
//! guard that ran only level 1 besides (the entropy optimizer is not
//! monotone in effort: on 1 MiB of consecutive u32 values, its level-10
//! command block split search misses a split that level 1 finds, ending
//! about 5 times larger).

use crate::budget::{BlockPlan, BlockSize, Budget};
use crate::checked;
use crate::dict::{DictIndex, DictTable};
use crate::entropy::{exact_bits, optimize_entropy, polish_from};
use crate::meta::Stages;
use crate::parse::{
    CostMode, DictMatcher, LABEL_BYTES, MatchSource, ParseConfig, SourcedInputs, build_match_table,
    build_match_table_capped, cached_match_table, end_cache, meta_block_len, rebase_start_cache,
    reparse_from, reparse_sourced, segment_span,
};
use crate::tier::{self, Tier};
use crate::types::{Effort, Error, Optimized, Options};
use krapfli::ir::{CompressedMetaBlock, MetaBlock, Stream};
use krapfli::{Limits, MetaBlockEnv, SerializeOptions, stream_bits};
use krapfli_lz::{Config, MatchTable};
use std::sync::Arc;

/// Largest input a 16-bit window covers.
const SMALL_WINDOW_INPUT: usize = (1 << 16) - 16;

/// Average dictionary references per position up to which a meta-block's
/// references are kept for all its parses (12 bytes each).
const DICT_TABLE_MATCHES_PER_BYTE: usize = 4;

/// Effort level from which the match finder runs in exact mode.
const EXACT_MATCH_EFFORT: u32 = 100;

/// Optimizes every meta-block of `stream`, which must decode to `data`, then
/// its meta-block structure (see [`crate::meta`]), going through the tiers
/// below the effort level first (see [`tier_chain`]).
///
/// The result decodes to the same bytes and is never larger than the input
/// nor than the result of a lower level. The output is a pure function of
/// the arguments.
///
/// # Errors
///
/// Returns an error if the stream is invalid, does not decode to `data`, or an
/// optimizer fails.
pub fn optimize_stream(stream: &Stream, data: &[u8], effort: &Effort) -> Result<Stream, Error> {
    optimize_stream_with(stream, data, effort, Stages::default())
}

/// [`optimize_stream`] under the limits and choices of `options`. When the
/// deadline passes (or the cancel flag is set) no new stage, meta-block,
/// round, or restart starts, and the best valid stream so far is returned
/// with [`Optimized::stopped`] set.
///
/// # Errors
///
/// As [`optimize_stream`].
pub fn optimize_stream_with_options(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    options: &Options,
) -> Result<Optimized, Error> {
    let stages = Stages {
        structure: true,
        level_one_guard: !options.single_tier,
    };
    let budget = Budget::new(options);
    let threads = if budget.memory_free() {
        options.threads
    } else {
        let wanted = crate::entropy::resolve_threads(options.threads);
        let whole = MetaBlockEnv {
            data,
            start: 0,
            window_bits: stream.window_bits,
        };
        let size = block_size(&whole, data.len(), effort);
        let fit = budget.entropy_threads(wanted, &size, effort.level);
        u32::try_from(fit).unwrap_or(1)
    };
    let _threads = crate::entropy::scoped_threads(threads);
    let out = run(stream, data, effort, stages, &budget)?;
    Ok(Optimized {
        stream: out,
        stopped: budget.stopped(),
    })
}

/// The effort levels a run at `level` goes through, in order: the top preset
/// of each lower tier (1, 5, 10, 100), then `level` itself. Running these one
/// at a time with [`Options::single_tier`], each from the previous result,
/// gives the same stream as one run at `level`.
#[must_use]
pub fn tier_chain(level: u32) -> Vec<u32> {
    tier::chain(level, 0)
}

/// [`optimize_stream`] running only the given `stages`; without the
/// level-one guard only the tier of the effort level runs.
pub(crate) fn optimize_stream_with(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    stages: Stages,
) -> Result<Stream, Error> {
    run(stream, data, effort, stages, &Budget::unlimited())
}

fn run(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    stages: Stages,
    budget: &Budget,
) -> Result<Stream, Error> {
    if effort.level == 0 || data.is_empty() {
        return Ok(stream.clone());
    }
    if krapfli::interpret(stream, &Limits::unlimited())? != data {
        return Err(Error::InvariantViolated(
            "stream does not decode to the data",
        ));
    }
    let dict: &DictIndex = match &budget.dict {
        Some(d) => d,
        None => DictIndex::shared()?,
    };
    let ctx = Ctx { dict, budget };
    let levels = if stages.level_one_guard {
        tier::chain(effort.level, 0)
    } else {
        Vec::from([effort.level])
    };
    let mut best = stream.clone();
    for level in levels {
        if budget.expired() {
            break;
        }
        best = run_tier(&best, data, &tier::at(effort, level), stages, &ctx)?;
    }
    Ok(best)
}

/// Shared inputs of the per-block pipeline.
pub(crate) struct Ctx<'a> {
    /// The static dictionary matcher.
    pub(crate) dict: &'a dyn DictMatcher,
    /// Time and memory limits.
    pub(crate) budget: &'a Budget,
}

/// One tier: the per-block pipeline, then the structure stage if the tier
/// has one. Never larger than `stream`.
fn run_tier(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    stages: Stages,
    ctx: &Ctx<'_>,
) -> Result<Stream, Error> {
    let blocks = optimize_blocks(stream, data, effort, ctx)?;
    let mut best = smaller(stream.clone(), blocks)?;
    match tier::of(effort.level).structure {
        Some(level) if stages.structure && whole_fits(ctx, data, effort) => {
            let structure = tier::at(effort, level);
            let restructured = crate::meta::restructure_with(&best, data, &structure, effort, ctx);
            best = keep_restructured(best, restructured)?;
        }
        // Without the structure stage, still try its cheapest part: the
        // 1-bit window header, which only inputs that fit a 16-bit window
        // can use.
        _ if data.len() <= SMALL_WINDOW_INPUT => {
            if let Some(lowered) = crate::meta::lower_window(&best, data) {
                best = smaller(best, lowered)?;
            }
        }
        _ => {}
    }
    let pieces = tier::of(effort.level).pieces;
    if cuts_pieces(
        stages.structure,
        pieces.len(),
        whole_fits(ctx, data, effort),
    ) {
        let cut = crate::meta::split_pieces(&best, data, effort, pieces, ctx);
        best = keep_restructured(best, cut)?;
    }
    Ok(best)
}

/// Whether the piece search runs: the structure stage is on, the tier has
/// `piece_sizes` piece sizes to try (not zero), and the whole input fits the
/// budget (`fits`, from [`whole_fits`]).
const fn cuts_pieces(structure: bool, piece_sizes: usize, fits: bool) -> bool {
    structure && piece_sizes > 0 && fits
}

/// Whether the structure stage may start: not expired, and the working set
/// of a meta-block as large as the input fits the memory budget (the stage
/// merges meta-blocks).
fn whole_fits(ctx: &Ctx<'_>, data: &[u8], effort: &Effort) -> bool {
    !ctx.budget.expired() && ctx.budget.fits_whole(data.len(), effort.level)
}

/// The result of the meta-block structure stage: `restructured` when it is
/// smaller than `best`, else `best` (no improvement is a normal outcome). An
/// error of the stage (an invalid stream, a result that does not decode to
/// the data, or a failed allocation) is returned, not hidden.
fn keep_restructured(best: Stream, restructured: Result<Stream, Error>) -> Result<Stream, Error> {
    smaller(best, restructured?)
}

/// Exact serialized size of `stream` in bytes (default serializer options).
fn bytes(stream: &Stream) -> Result<u64, Error> {
    let bits = stream_bits(stream, &SerializeOptions::default())?;
    Ok(checked::bytes_for_bits(bits))
}

/// The smaller of two streams by exact serialized size (`a` on a tie).
pub(crate) fn smaller(a: Stream, b: Stream) -> Result<Stream, Error> {
    if bytes(&b)? < bytes(&a)? {
        Ok(b)
    } else {
        Ok(a)
    }
}

/// Runs the per-block pipeline on every compressed meta-block of `stream`.
/// Once the budget expires, the remaining meta-blocks are kept as they are
/// (with their distance codes repaired for the new distance cache).
fn optimize_blocks(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    ctx: &Ctx<'_>,
) -> Result<Stream, Error> {
    let (_, traces) = krapfli::interpret::execute(stream, &Limits::unlimited())?;
    let mut out = stream.clone();
    let window_bits = out.window_bits;
    let mut cache = krapfli::distance::DistanceCache::default().0;
    for (block, trace) in out.meta_blocks.iter_mut().zip(&traces) {
        let MetaBlock::Compressed(mb) = block else {
            continue;
        };
        let env = MetaBlockEnv {
            data,
            start: trace.start,
            window_bits,
        };
        cache = if ctx.budget.expired() {
            rebase_start_cache(mb, &env, cache)?;
            end_cache(mb, &env, cache)?
        } else {
            optimize_block(mb, &env, effort, cache, ctx)?
        };
    }
    Ok(out)
}

/// Match finder configuration for an effort level.
fn match_config(effort: &Effort) -> Config {
    if effort.level >= EXACT_MATCH_EFFORT {
        Config::exact()
    } else {
        Config::practical()
    }
}

/// The match table of a meta-block of `len` bytes with at most
/// `max_matches` matches (`None` past that), from the shared cache when
/// there is one and no memory budget.
fn match_table(
    budget: &Budget,
    env: &MetaBlockEnv<'_>,
    len: usize,
    config: Config,
    max_matches: usize,
) -> Result<Option<Arc<MatchTable>>, Error> {
    match &budget.tables {
        Some(cache) if budget.memory_free() => {
            cached_match_table(cache, env, len, config).map(Some)
        }
        _ => Ok(build_match_table_capped(env, len, config, max_matches)?.map(Arc::new)),
    }
}

/// Parser settings of a tier under the plan of a meta-block.
fn parse_config(effort: &Effort, tier: &Tier, plan: &BlockPlan) -> ParseConfig {
    let config = ParseConfig::from_effort(&tier::at(effort, tier.parse_level));
    ParseConfig {
        label_memory: config.label_memory.min(plan.label_memory),
        ..config
    }
}

/// The sizes the memory budget charges for a meta-block of `len` bytes at
/// `effort`.
fn block_size(env: &MetaBlockEnv<'_>, len: usize, effort: &Effort) -> BlockSize {
    let parse_level = tier::of(effort.level).parse_level;
    let config = ParseConfig::from_effort(&tier::at(effort, parse_level));
    let finder = match_config(effort);
    let window = 1usize
        .checked_shl(u32::from(env.window_bits))
        .unwrap_or(usize::MAX)
        .min(finder.max_distance);
    BlockSize {
        len,
        indexed: env.start.saturating_add(len).min(window.saturating_add(1)),
        data_len: env.data.len(),
        span: segment_span(&config, len),
        label_bytes: LABEL_BYTES,
        labels: config.labels,
    }
}

/// Whether a meta-block is parsed more than once.
fn several_parses(tier: &Tier, config: &ParseConfig) -> bool {
    tier.rounds > 1 || tier.restarts > 0 || !tier.basins.is_empty() || config.iterations > 1
}

/// The dictionary references of every position of a meta-block of `len`
/// bytes, found once for all its parses: only when it is parsed more than
/// once and keeps its match table without a memory budget.
fn dict_table<'a>(
    ctx: &Ctx<'a>,
    env: &MetaBlockEnv<'a>,
    len: usize,
    several: bool,
) -> Result<Option<DictTable<'a>>, Error> {
    if !several || !ctx.budget.keeps_dict_table(len) {
        return Ok(None);
    }
    let end = env.start.saturating_add(len);
    // The parser reads the data up to the end of the meta-block.
    let Some(data) = env.data.get(..end) else {
        return Ok(None);
    };
    // A cache of the dictionary references: past this many per position
    // (repetitive data can match many words at every position) the parses
    // search the dictionary themselves and find the same references.
    let cap = len.saturating_mul(DICT_TABLE_MATCHES_PER_BYTE);
    DictTable::build(ctx.dict, data, env.start..end, cap)
}

/// Optimizes one meta-block and returns the distance cache at its end.
pub(crate) fn optimize_block(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
    start_cache: [u32; 4],
    ctx: &Ctx<'_>,
) -> Result<[u32; 4], Error> {
    rebase_start_cache(mb, env, start_cache)?;
    let len = meta_block_len(mb, env)?;
    let tier = tier::of(effort.level);
    let size = block_size(env, len, effort);
    let Some(plan) = ctx.budget.plan_block(&size, effort.level) else {
        // Not even the smallest parse fits the memory budget: keep the block.
        return end_cache(mb, env, start_cache);
    };
    let table = match plan.table {
        Some(cap) => match_table(ctx.budget, env, len, match_config(effort), cap)?,
        None => None,
    };
    let config = parse_config(effort, &tier, &plan);
    let dict_table = dict_table(ctx, env, len, several_parses(&tier, &config))?;
    let inputs = SourcedInputs {
        start_cache,
        matches: table.as_deref().map_or(
            MatchSource::Finder(match_config(effort)),
            MatchSource::Table,
        ),
        dict: Some(dict_table.as_ref().map_or(ctx.dict, |t| t)),
    };
    let step = Step {
        tier,
        entropy: tier::at(effort, tier.entropy_level),
        budget: ctx.budget,
    };
    let initial = exact_bits(mb, env)?;
    let (mut bits, mut current) = refine(mb, env, &step, (&config, &inputs), initial)?;
    for variant in restarts(effort, &tier, &config, env.start) {
        if ctx.budget.expired() {
            break;
        }
        let mut cand = mb.clone();
        let parsed = reparse_from(&mut cand, env, &variant, &inputs, current)?.bits_after;
        let polished = polish_from(&mut cand, env, &step.entropy, parsed)?;
        let (now, last) = refine(&mut cand, env, &step, (&config, &inputs), polished)?;
        if now < bits {
            *mb = cand;
            (bits, current) = (now, last);
        }
    }
    for &min_len in tier.basins {
        if ctx.budget.expired() {
            break;
        }
        let mut cand = mb.clone();
        let basin = Basin {
            min_len,
            len,
            table: ctx.budget.memory_free(),
        };
        basin_parse(&mut cand, env, (effort, &basin), (&config, &inputs))?;
        let polished = optimize_entropy(&mut cand, env, &step.entropy)?.bits_after;
        let (now, _) = refine(&mut cand, env, &step, (&config, &inputs), polished)?;
        if now < bits {
            *mb = cand;
            bits = now;
        }
    }
    end_cache(mb, env, start_cache)
}

/// A basin restart's first parse: `mb` re-parsed once (taken even if
/// larger) with explicit matches shorter than `min_len` removed from the
/// match frontiers (short distance codes and dictionary references stay),
/// so the refinement that follows starts from a structurally different
/// parse. On `world-atlas-2.0.2-land-110m.json` at effort 10, a minimum of
/// 8 then three ordinary rounds gained 2.3%.
fn basin_parse(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    (effort, basin): (&Effort, &Basin),
    (config, inputs): (&ParseConfig, &SourcedInputs<'_>),
) -> Result<(), Error> {
    let base = match_config(effort);
    let min_len = basin.min_len;
    let finder = Config {
        min_len: min_len.max(base.min_len),
        nice_len: base.nice_len.map(|n| n.max(min_len)),
        ..base
    };
    // Under a memory budget a second table is not charged for: the
    // restricted parse runs the finder.
    let table = match inputs.matches {
        MatchSource::Table(_) if basin.table => Some(build_match_table(env, basin.len, finder)?),
        _ => None,
    };
    let restricted = SourcedInputs {
        matches: table
            .as_ref()
            .map_or(MatchSource::Finder(finder), MatchSource::Table),
        ..*inputs
    };
    let forced = ParseConfig {
        perturb: Some((effort.seed, 0.0)),
        ..*config
    };
    reparse_sourced(mb, env, &forced, &restricted)?;
    Ok(())
}

/// A basin restart of a meta-block of `len` bytes.
struct Basin {
    /// Shortest explicit match kept.
    min_len: u32,
    /// Bytes of the meta-block.
    len: usize,
    /// Whether the restricted parse may build its own match table.
    table: bool,
}

/// What one refinement does.
struct Step<'a> {
    tier: Tier,
    entropy: Effort,
    budget: &'a Budget,
}

/// Alternates parsing and entropy optimization until a round brings no
/// exact gain, the round budget is spent, or the time budget expires.
/// `bits` is the exact bits of `mb`; returns the exact bits of the best
/// round and of `mb` on return (the costs each step reports, which equal
/// [`exact_bits`], so it is not computed again).
fn refine(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    step: &Step<'_>,
    (config, inputs): (&ParseConfig, &SourcedInputs<'_>),
    mut bits: u64,
) -> Result<(u64, u64), Error> {
    let mut current = bits;
    for round in 0..step.tier.rounds {
        if round > 0 && step.budget.expired() {
            break;
        }
        let parsed = reparse_from(mb, env, config, inputs, current)?.bits_after;
        current = polish_from(mb, env, &step.entropy, parsed)?;
        if current >= bits {
            break;
        }
        bits = current;
    }
    Ok((bits, current))
}

/// Relative size of the symbol cost perturbation of a restart (5%, 15% and
/// 30% gave the same median gain on the dev sample).
const PERTURB_SCALE: f64 = 0.15;

/// Parser settings of the restarts of a tier: each starts from the
/// converged block, parses once under other symbol costs to leave the local
/// optimum (always taken, even if larger), and is refined again; the
/// smallest result is kept. The first restart of a tier with `kick` prices
/// symbols by the code lengths of an optimal prefix code of the converged
/// statistics (the integer costs the serializer really pays) instead of
/// their Shannon costs: on the effort 10 results of 11 dev files this kick
/// beat a 5% perturbation on 10 and one more plain round on all 11. The
/// other restarts perturb the costs (seeded by `Effort::seed`, the restart,
/// and the block position).
fn restarts(effort: &Effort, tier: &Tier, config: &ParseConfig, start: usize) -> Vec<ParseConfig> {
    let position = u64::try_from(start).unwrap_or(u64::MAX);
    (1..=tier.restarts)
        .map(|k| {
            let seed = effort.seed
                ^ position.rotate_left(17)
                ^ u64::from(k).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            if k == 1 && tier.kick {
                ParseConfig {
                    cost_mode: CostMode::CodeLengths,
                    perturb: Some((seed, 0.0)),
                    ..*config
                }
            } else {
                ParseConfig {
                    perturb: Some((seed, PERTURB_SCALE)),
                    ..*config
                }
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
