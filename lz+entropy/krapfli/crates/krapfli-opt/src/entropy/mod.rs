// SPDX-License-Identifier: MIT
//! The entropy-stage optimizer.
//!
//! Keeps the commands and literals of a compressed meta-block and
//! re-optimizes everything else: literal, command, and distance block
//! splits; literal context modes (per block type); literal and distance
//! context maps (assignment and number of trees); and the distance
//! parameters. Every accepted change is confirmed with the exact serialized
//! cost ([`krapfli::meta_block_cost`] with codes rebuilt), so the result is
//! never larger than the input; when nothing improves, the input is left
//! exactly as it was.
//!
//! Search is driven by fast models (entropy tables for dynamic-programming
//! re-splits and cluster moves) and a near-exact per-category cost (real
//! optimal codes and their real header encodings, the real context map
//! encoding, and the block switch codes).
//!
//! Per category, candidate layouts start from the incoming split (with
//! several switch costs), from fresh splits of several type counts, from
//! the incoming split coarsened to fewer types, and (at high effort) from
//! seeded random splits. Each candidate alternates context mode choice,
//! re-clustering of the context map (from scratch and incrementally, with
//! Lloyd passes, cost-aware unit moves, and map-aware greedy merging), and
//! dynamic-programming re-splitting, keeping its best layout. The best few
//! candidates are checked with the exact cost.

mod category;
mod cluster;
mod cost;
mod engine;
mod kernel;
mod map_cost;
mod memo;
mod merge;
mod modes;
mod moves;
mod naive;
mod plan;
mod pool;
mod rows;
mod search;
mod split;
mod streams;

use crate::checked;
use crate::types::{Effort, Error, Outcome};
use category::Kind;
pub(crate) use cost::{entropy_bits as shannon_bits, f64_of as count_f64};
use krapfli::ir::{CompressedMetaBlock, DistanceParams};
use krapfli::{MetaBlockEnv, SerializeOptions, meta_block_cost};
pub use plan::{Pass, Passes};
use plan::{Plan, Rng};

/// While the returned guard is alive, entropy calls on this thread that do
/// not name a thread count use at most `threads` workers (0: no change).
pub(crate) fn scoped_threads(threads: u32) -> pool::Scoped {
    pool::Scoped::new(threads)
}

/// The worker count a request of `threads` resolves to (0: the innermost
/// [`scoped_threads`] count, else the available parallelism, at most 8).
pub(crate) fn resolve_threads(threads: u32) -> usize {
    pool::resolve(threads)
}
use streams::Streams;

/// An invalid-IR error.
fn invalid(what: &'static str) -> Error {
    Error::Core(krapfli::Error::InvalidIr(what))
}

/// Exact bits of `mb` with codes rebuilt by the serializer.
///
/// # Errors
/// [`Error::Core`] if `mb` is invalid.
pub fn exact_bits(mb: &CompressedMetaBlock, env: &MetaBlockEnv<'_>) -> Result<u64, Error> {
    let opts = SerializeOptions {
        keep_codes: false,
        ..SerializeOptions::default()
    };
    Ok(meta_block_cost(mb, env, &opts)?.total())
}

/// Runs every entropy sub-pass on `mb` (see the module documentation).
///
/// `env.data` must hold the decoded output up to the end of `mb`. On
/// return `mb` is valid, decodes to the same bytes, and its exact cost is
/// not larger than before; `mb.codes` is `None` if anything changed.
///
/// # Errors
/// [`Error::Core`] if `mb` is invalid, [`Error::AllocationFailed`] if
/// working memory cannot be allocated. `mb` is unchanged on error.
pub fn optimize_entropy(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
) -> Result<Outcome, Error> {
    optimize_entropy_with(mb, env, effort, Passes::all())
}

/// Like [`optimize_entropy`], running only the sub-passes in `passes`.
///
/// # Errors
/// As [`optimize_entropy`].
pub fn optimize_entropy_with(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
    passes: Passes,
) -> Result<Outcome, Error> {
    let options = EntropyOptions {
        passes,
        ..EntropyOptions::default()
    };
    optimize_entropy_opts(mb, env, effort, options)
}

/// Options of the entropy optimizer besides the effort level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EntropyOptions {
    /// Enabled sub-passes.
    pub passes: Passes,
    /// Most worker threads to use; 0 means the available parallelism, at
    /// most 8. The output does not depend on this value.
    pub threads: u32,
}

/// Like [`optimize_entropy`], with explicit [`EntropyOptions`] (sub-passes
/// and thread limit).
///
/// # Errors
/// As [`optimize_entropy`].
pub fn optimize_entropy_opts(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
    options: EntropyOptions,
) -> Result<Outcome, Error> {
    let before = exact_bits(mb, env)?;
    optimize_entropy_from(mb, env, effort, options, before)
}

/// [`optimize_entropy_opts`] given `before`, the [`exact_bits`] of `mb`
/// (what it would compute first). The returned `bits_after` is the
/// [`exact_bits`] of `mb` on return.
///
/// # Errors
/// As [`optimize_entropy`].
pub(crate) fn optimize_entropy_from(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
    options: EntropyOptions,
    before: u64,
) -> Result<Outcome, Error> {
    let threads = pool::resolve(options.threads);
    let plan = Plan::new(effort, options.passes, threads);
    let mut session = Session::new(mb, env, (effort, before), plan)?;
    let bits_before = session.best_bits;
    if effort.level > 0 {
        session.run(options.passes)?;
    }
    if session.best_bits < bits_before {
        *mb = session.best;
    }
    Ok(Outcome {
        bits_before,
        bits_after: session.best_bits.min(bits_before),
    })
}

/// [`optimize_entropy`] given `before`, the [`exact_bits`] of `mb`; returns
/// the [`exact_bits`] of `mb` on return.
///
/// # Errors
/// As [`optimize_entropy`].
pub(crate) fn polish_from(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
    before: u64,
) -> Result<u64, Error> {
    let options = EntropyOptions {
        passes: Passes::all(),
        ..EntropyOptions::default()
    };
    Ok(optimize_entropy_from(mb, env, effort, options, before)?.bits_after)
}

/// Optimizes only the literal block split, context modes, and context map.
///
/// # Errors
/// As [`optimize_entropy`].
pub fn optimize_literals(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
) -> Result<Outcome, Error> {
    let passes = Passes::all()
        .without(Pass::Commands)
        .without(Pass::Distances)
        .without(Pass::DistanceParams);
    optimize_entropy_with(mb, env, effort, passes)
}

/// Optimizes only the command block split.
///
/// # Errors
/// As [`optimize_entropy`].
pub fn optimize_commands(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
) -> Result<Outcome, Error> {
    let passes = Passes::all()
        .without(Pass::Literals)
        .without(Pass::Distances)
        .without(Pass::DistanceParams);
    optimize_entropy_with(mb, env, effort, passes)
}

/// Optimizes only the distance block split and context map.
///
/// # Errors
/// As [`optimize_entropy`].
pub fn optimize_distances(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
) -> Result<Outcome, Error> {
    let passes = Passes::all()
        .without(Pass::Literals)
        .without(Pass::Commands)
        .without(Pass::DistanceParams);
    optimize_entropy_with(mb, env, effort, passes)
}

/// Optimizes only the distance parameters (with the distance split and map
/// re-optimized for the most promising candidates).
///
/// # Errors
/// As [`optimize_entropy`].
pub fn optimize_distance_params(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    effort: &Effort,
) -> Result<Outcome, Error> {
    let passes = Passes::all()
        .without(Pass::Literals)
        .without(Pass::Commands)
        .without(Pass::Distances);
    optimize_entropy_with(mb, env, effort, passes)
}

/// Exact costs of `best` with each layout of `group` applied in turn to one
/// working copy (`None` where the candidate equals `best`).
fn cost_group(
    kind: Kind,
    best: &CompressedMetaBlock,
    group: &[engine::Layout],
    env: &MetaBlockEnv<'_>,
) -> Result<Vec<Option<u64>>, Error> {
    let mut work = best.clone();
    let mut costs = checked::with_capacity(group.len());
    for layout in group {
        category::apply(kind, &mut work, layout);
        costs.push(if work == *best {
            None
        } else {
            Some(exact_bits(&work, env)?)
        });
    }
    Ok(costs)
}

/// The best meta-block found so far and everything needed to improve it.
struct Session<'a, 'e> {
    env: &'a MetaBlockEnv<'e>,
    streams: Streams,
    best: CompressedMetaBlock,
    best_bits: u64,
    plan: Plan,
    rng: Rng,
}

impl<'a, 'e> Session<'a, 'e> {
    fn new(
        mb: &CompressedMetaBlock,
        env: &'a MetaBlockEnv<'e>,
        (effort, best_bits): (&Effort, u64),
        plan: Plan,
    ) -> Result<Self, Error> {
        let streams = Streams::extract(mb, env)?;
        Ok(Self {
            env,
            streams,
            best: mb.clone(),
            best_bits,
            plan,
            rng: Rng::new(effort.seed),
        })
    }

    fn run(&mut self, passes: Passes) -> Result<(), Error> {
        for _ in 0..self.plan.outer {
            let mut improved = false;
            if passes.has(Pass::DistanceParams) {
                improved |= self.distance_params()?;
            }
            if passes.has(Pass::Literals) {
                improved |= self.category(Kind::Literal)?;
            }
            if passes.has(Pass::Commands) {
                improved |= self.category(Kind::Command)?;
            }
            if passes.has(Pass::Distances) {
                improved |= self.category(Kind::Distance)?;
            }
            if !improved {
                break;
            }
        }
        if passes.has(Pass::Literals) && !self.plan.literal_trees.is_empty() {
            self.literal_clusters()?;
        }
        Ok(())
    }

    /// Offers the literal context maps clustered from scratch by Shannon
    /// cost ([`naive`]) at the plan's multiples of the current tree count.
    fn literal_clusters(&mut self) -> Result<bool, Error> {
        let src = category::source(Kind::Literal, &self.streams, &[], 0);
        let n = src.symbols.len();
        if n == 0 {
            return Ok(false);
        }
        let layout = category::layout_of(Kind::Literal, &self.best, n)?;
        let units = engine::unit_hists(&src, &layout)?;
        let trees = engine::tree_count(&layout.map);
        let counts: Vec<usize> = self
            .plan
            .literal_trees
            .iter()
            .map(|&m| m.saturating_mul(trees))
            .collect();
        let mut improved = false;
        for map in naive::maps(&units, &counts)? {
            let mut cand = self.best.clone();
            let candidate = engine::Layout {
                map,
                ..layout.clone()
            };
            category::apply(Kind::Literal, &mut cand, &candidate);
            improved |= self.offer(cand)?;
        }
        Ok(improved)
    }

    /// Accepts `candidate` if its exact cost is lower.
    fn offer(&mut self, candidate: CompressedMetaBlock) -> Result<bool, Error> {
        let bits = exact_bits(&candidate, self.env)?;
        if bits < self.best_bits {
            self.best = candidate;
            self.best_bits = bits;
            return Ok(true);
        }
        Ok(false)
    }

    /// Distance symbols under the current parameters.
    fn dist_symbols(&self, params: DistanceParams) -> Result<Vec<u16>, Error> {
        self.streams
            .distance_symbols(params)
            .map(|(s, _)| s)
            .ok_or(invalid("distance not encodable"))
    }

    fn category(&mut self, kind: Kind) -> Result<bool, Error> {
        let params = self.best.distance_params;
        let dist = self.dist_symbols(params)?;
        let alphabet = usize::try_from(params.alphabet_size()).map_err(|_| invalid("alphabet"))?;
        let src = category::source(kind, &self.streams, &dist, alphabet);
        let n = src.symbols.len();
        if n == 0 {
            return Ok(false);
        }
        let incoming = category::layout_of(kind, &self.best, n)?;
        let candidates = search::candidates(kind, &src, &incoming, &self.plan, &mut self.rng)?;
        // A candidate overwrites every field of its category, so it is the
        // same meta-block whether or not an earlier candidate was accepted:
        // exact costs can be computed up front (in parallel, each worker
        // applying its candidates in turn to one copy of the best block). A
        // candidate equal to the current best cannot be cheaper and is not
        // costed.
        let workers = self.plan.threads.clamp(1, candidates.len().max(1));
        let per = checked::div_ceil(candidates.len(), workers).max(1);
        let groups: Vec<&[engine::Layout]> = checked::chunks(&candidates, per).collect();
        let (best, env) = (&self.best, self.env);
        let costs = pool::map(&groups, workers, |group| cost_group(kind, best, group, env))?;
        let mut winner: Option<(usize, u64)> = None;
        for (i, bits) in costs.into_iter().flatten().enumerate() {
            if let Some(bits) = bits
                && bits < winner.map_or(self.best_bits, |w| w.1)
            {
                winner = Some((i, bits));
            }
        }
        let Some((i, bits)) = winner else {
            return Ok(false);
        };
        let layout = candidates.get(i).ok_or(invalid("candidate"))?;
        category::apply(kind, &mut self.best, layout);
        self.best_bits = bits;
        Ok(true)
    }

    fn distance_params(&mut self) -> Result<bool, Error> {
        let ranked = search::rank_distance_params(&self.streams, &self.best)?;
        let mut improved = false;
        for params in ranked.into_iter().take(self.plan.dist_top.max(1)) {
            let dist = self.dist_symbols(params)?;
            let alphabet =
                usize::try_from(params.alphabet_size()).map_err(|_| invalid("alphabet"))?;
            let src = category::source(Kind::Distance, &self.streams, &dist, alphabet);
            let mut mb = self.best.clone();
            mb.distance_params = params;
            mb.codes = None;
            if !src.symbols.is_empty() {
                let incoming = category::layout_of(Kind::Distance, &mb, src.symbols.len())?;
                let switch = category::base_switch(Kind::Distance, &incoming);
                let cfg = category::config(Kind::Distance, &self.plan, switch);
                let (layout, _) = category::run(&src, &incoming, &cfg)?;
                category::apply(Kind::Distance, &mut mb, &layout);
            }
            improved |= self.offer(mb)?;
        }
        Ok(improved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An explicit thread count is used as is, with or without a scope; 0
    /// means the innermost scope, else the available parallelism (at most 8).
    #[test]
    fn resolve_threads_counts() {
        for n in [1u32, 2, 3, 7, 8, 64] {
            assert_eq!(resolve_threads(n), usize::try_from(n).unwrap());
        }
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(resolve_threads(0), available.min(8));
        {
            let _outer = scoped_threads(3);
            assert_eq!(resolve_threads(0), 3);
            assert_eq!(resolve_threads(5), 5);
            {
                let _inner = scoped_threads(2);
                assert_eq!(resolve_threads(0), 2);
            }
            assert_eq!(resolve_threads(0), 3);
            // A scope of 0 restores the default (it does not keep the outer count).
            let _default = scoped_threads(0);
            assert_eq!(resolve_threads(0), available.min(8));
        }
        assert_eq!(resolve_threads(0), available.min(8));
    }

    /// Clustering the literal context maps from scratch reports whether one
    /// of the maps made the block smaller.
    #[test]
    fn literal_clusters_reports_a_gain() {
        let data = crate::golden_tests::sample(8, 30_000);
        let params = krapfli_cref::Params::new(5, 18).unwrap();
        let bytes = krapfli_cref::compress(&data, &params).unwrap();
        let stream = krapfli::parse(&bytes, &krapfli::Limits::unlimited()).unwrap();
        let mb = stream
            .meta_blocks
            .iter()
            .find_map(|b| match b {
                krapfli::ir::MetaBlock::Compressed(mb) => Some(mb),
                krapfli::ir::MetaBlock::Uncompressed(_) => None,
            })
            .unwrap();
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits: stream.window_bits,
        };
        let effort = Effort {
            level: 100,
            seed: 0,
        };
        let before = exact_bits(mb, &env).unwrap();
        let plan = Plan::new(&effort, Passes::all(), 1);
        let mut session = Session::new(mb, &env, (&effort, before), plan).unwrap();
        assert!(session.literal_clusters().unwrap());
        let after = session.best_bits;
        assert!(after < before);
        assert_eq!(exact_bits(&session.best, &env).unwrap(), after);
    }
}
