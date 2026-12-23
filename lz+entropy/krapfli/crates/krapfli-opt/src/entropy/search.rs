// SPDX-License-Identifier: MIT
//! Candidate generation: which starting layouts and switch costs to try,
//! and the distance parameter ranking.

use super::category::{self, Kind, Seed};
use super::engine::{self, Config, Layout, Source};
use super::memo::LayoutMemo;
use super::plan::{Plan, Rng};
use super::streams::Streams;
use crate::checked;
use crate::types::Error;
use krapfli::ir::{CompressedMetaBlock, DistanceParams};

/// Most candidates checked with the exact cost per category.
const EXACT_CHECKS: usize = 3;

/// Optimized candidate layouts for one category, best estimate first.
pub(super) fn candidates(
    kind: Kind,
    src: &Source<'_>,
    incoming: &Layout,
    plan: &Plan,
    rng: &mut Rng,
) -> Result<Vec<Layout>, Error> {
    let memo = LayoutMemo::default();
    let src = &Source {
        memo: Some(&memo),
        ..*src
    };
    let base = category::base_switch(kind, incoming);
    let scales = if kind == Kind::Literal {
        &plan.switch_scales
    } else {
        &plan.switch_scales_cheap
    };
    let mut jobs: Vec<(Layout, Config)> = Vec::new();
    for &scale in scales {
        jobs.push((incoming.clone(), category::config(kind, plan, base * scale)));
    }
    let cfg = category::config(kind, plan, base);
    if incoming.num_types > 2 {
        for &k in &plan.coarse_types {
            if k < incoming.num_types {
                jobs.push((category::coarse_layout(src, incoming, k)?, cfg));
            }
        }
    }
    let fresh = if kind == Kind::Literal {
        &plan.fresh_types
    } else {
        &plan.fresh_types_cheap
    };
    for &(k, lloyd) in fresh {
        let seed = Seed {
            types: k,
            switch: base,
            lloyd,
        };
        jobs.push((category::fresh_layout(src, incoming, &seed, None)?, cfg));
    }
    for _ in 0..plan.restarts {
        let k = rng.below(48).saturating_add(2);
        let scale = rng.uniform(0.4, 2.5);
        let seed = Seed {
            types: k,
            switch: base * scale,
            lloyd: plan.lloyd,
        };
        let start = category::fresh_layout(src, incoming, &seed, Some(rng))?;
        jobs.push((start, category::config(kind, plan, base * scale)));
    }
    let mut pool = run_all(src, &jobs, plan)?;
    // Polish the best candidate with every other switch cost.
    if let Some(best) = best_of(&pool) {
        let polish: Vec<(Layout, Config)> = scales
            .iter()
            .map(|&scale| (best.clone(), category::config(kind, plan, base * scale)))
            .collect();
        pool.extend(run_all(src, &polish, plan)?);
    }
    checked::sort_by_total(&mut pool, |a, b| a.0.total_cmp(&b.0));
    pool.dedup_by(|a, b| a.1 == b.1);
    Ok(pool
        .into_iter()
        .take(EXACT_CHECKS)
        .map(|(_, l)| l)
        .collect())
}

/// Runs every job on at most `plan.threads` threads; results keep job order.
///
/// Jobs that start from the same layout under configurations differing only
/// in the switch cost share the switch-independent first step.
fn run_all(
    src: &Source<'_>,
    jobs: &[(Layout, Config)],
    plan: &Plan,
) -> Result<Vec<(f64, Layout)>, Error> {
    // Index of the shared start of every job.
    let mut leaders: Vec<usize> = Vec::new();
    let mut start_of: Vec<usize> = checked::with_capacity(jobs.len());
    for (i, (layout, cfg)) in jobs.iter().enumerate() {
        let found = leaders.iter().position(|&l| {
            jobs.get(l)
                .is_some_and(|(ll, lc)| ll == layout && engine::same_start(lc, cfg))
        });
        start_of.push(found.unwrap_or(leaders.len()));
        if found.is_none() {
            leaders.push(i);
        }
    }
    let starts = super::pool::map(&leaders, plan.threads, |&l| {
        let (layout, cfg) = jobs.get(l).ok_or(Error::InvariantViolated("job"))?;
        engine::start(src, layout, cfg)
    })?;
    let indexes: Vec<usize> = (0..jobs.len()).collect();
    super::pool::map(&indexes, plan.threads, |&i| {
        let cfg = jobs.get(i).map(|j| &j.1);
        let state = start_of.get(i).and_then(|&s| starts.get(s));
        let (Some(cfg), Some(state)) = (cfg, state) else {
            return Err(Error::InvariantViolated("job"));
        };
        let (layout, cost) = engine::finish(src, state.clone(), cfg)?;
        Ok((cost, layout))
    })
}

fn best_of(pool: &[(f64, Layout)]) -> Option<Layout> {
    pool.iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, l)| l.clone())
}

/// Every valid distance parameter pair, ranked by the estimated cost of the
/// distance stream under the current distance split and context map.
pub(super) fn rank_distance_params(
    streams: &Streams,
    mb: &CompressedMetaBlock,
) -> Result<Vec<DistanceParams>, Error> {
    let n = streams.distances.len();
    let layout = category::layout_of(Kind::Distance, mb, n)?;
    let mut scored: Vec<(f64, DistanceParams)> = Vec::new();
    for npostfix in 0..=3u8 {
        for field in 0..=15u8 {
            let Ok(params) = DistanceParams::new(npostfix, field.wrapping_shl(u32::from(npostfix)))
            else {
                continue;
            };
            let Some((symbols, extra)) = streams.distance_symbols(params) else {
                continue;
            };
            let alphabet = usize::try_from(params.alphabet_size()).unwrap_or(usize::MAX);
            let src = category::source(Kind::Distance, streams, &symbols, alphabet);
            let cost = engine::evaluate(&src, &layout)? + super::cost::f64_of(extra);
            scored.push((cost, params));
        }
    }
    checked::sort_by_total(&mut scored, |a, b| a.0.total_cmp(&b.0));
    Ok(scored.into_iter().map(|(_, p)| p).collect())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;
    use crate::entropy::plan::Passes;
    use crate::types::Effort;
    use krapfli::ir::MetaBlock;
    use krapfli::{Limits, MetaBlockEnv};

    /// A digest of every field of the layouts.
    fn digest(layouts: &[Layout]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: u64| h = (h ^ b).wrapping_mul(0x0100_0000_01b3);
        for l in layouts {
            eat(u64::try_from(l.num_types).unwrap());
            for &v in l.types.iter().chain(&l.modes).chain(&l.map) {
                eat(u64::from(v));
            }
        }
        h
    }

    /// The candidates of category `kind` of the first meta-block of a
    /// quality 9 stream of a sample, at `level`.
    fn candidates_of(kind: Kind, level: u32) -> Vec<Layout> {
        let data = crate::golden_tests::sample(1, 6000);
        let params = krapfli_cref::Params::new(9, 18).unwrap();
        let bytes = krapfli_cref::compress(&data, &params).unwrap();
        let stream = krapfli::parse(&bytes, &Limits::unlimited()).unwrap();
        let mb = stream
            .meta_blocks
            .iter()
            .find_map(|b| match b {
                MetaBlock::Compressed(mb) => Some(&**mb),
                MetaBlock::Uncompressed(_) => None,
            })
            .unwrap();
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits: stream.window_bits,
        };
        let streams = Streams::extract(mb, &env).unwrap();
        let (dist, _) = streams.distance_symbols(mb.distance_params).unwrap();
        let alphabet = usize::try_from(mb.distance_params.alphabet_size()).unwrap();
        let src = category::source(kind, &streams, &dist, alphabet);
        let incoming = category::layout_of(kind, mb, src.symbols.len()).unwrap();
        let plan = Plan::new(&Effort { level, seed: 0 }, Passes::all(), 1);
        candidates(kind, &src, &incoming, &plan, &mut Rng::new(0)).unwrap()
    }

    #[test]
    fn candidates_are_pinned() {
        // Equal layouts with equal estimates are dropped.
        let c = candidates_of(Kind::Literal, 5);
        assert_eq!(c.len(), EXACT_CHECKS);
        assert!(c[0] != c[1] && c[1] != c[2] && c[0] != c[2]);
        assert_eq!(digest(&c), 1_173_828_671_937_050_992);
        // Restarts start at level 50.
        let c = candidates_of(Kind::Literal, 50);
        assert_eq!(c.len(), EXACT_CHECKS);
        assert_eq!(digest(&c), 2_173_835_459_068_705_449);
        // Other categories, and the research level (more restarts).
        let digests: Vec<u64> = [
            (Kind::Command, 50),
            (Kind::Distance, 50),
            (Kind::Command, 500),
            (Kind::Literal, 500),
        ]
        .iter()
        .map(|&(kind, level)| digest(&candidates_of(kind, level)))
        .collect();
        assert_eq!(
            digests,
            [
                11_283_168_428_922_785_106,
                2_698_801_263_398_012_408,
                11_283_168_428_922_785_106,
                17_134_273_993_536_313_687
            ]
        );
    }
}
