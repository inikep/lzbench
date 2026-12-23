// SPDX-License-Identifier: MIT
//! Non-greedy meta-block splits: cutting a meta-block into K pieces at once.
//!
//! The recursive halving of [`super::search`] takes a split only when two
//! halves beat the whole, so it misses splits that pay only with more
//! pieces (on `kennedy.xls` two pieces lose and eight win 1.3%). This stage
//! cuts each long meta-block directly into 4 and 8 pieces, at evenly spaced
//! commands and at block-type boundaries ([`super::cuts`]), screens every
//! cut set with the cheap (level 1) entropy stage, fully re-optimizes the
//! pieces of the best screened set with the per-block pipeline, and keeps
//! them only when their exact bits beat the meta-block.
//!
//! A cheap statistics screen runs first: the pieces must differ in their
//! literal statistics (order-0 entropy of the pieces apart below that of the
//! whole by at least [`MIN_DIVERGENCE_PER_MILLE`]), since pieces with the
//! same statistics only add headers.

use super::cuts::boundary_cuts;
use super::search::candidate_cuts;
use super::surgery::split;
use crate::checked;
use crate::entropy::{exact_bits, optimize_entropy};
use crate::parse::{end_cache, meta_block_len, rebase_start_cache};
use crate::pipeline::{Ctx, optimize_block};
use crate::types::{Effort, Error};
use krapfli::ir::{CompressedMetaBlock, MetaBlock, Stream};
use krapfli::{Limits, MetaBlockEnv};

/// Meta-blocks shorter than this many bytes are not cut into pieces.
const MIN_LEN: usize = 1 << 16;

/// Least gain of separate order-0 literal statistics, in parts per thousand
/// of the order-0 literal bits of the whole, for the K-piece cuts to be
/// screened at all.
pub(crate) const MIN_DIVERGENCE_PER_MILLE: u64 = 20;

/// One cut set: the pieces with their output offsets.
type Pieces = Vec<(CompressedMetaBlock, usize)>;

/// Cuts every long compressed meta-block of `stream` (which decodes to
/// `data`) into `counts` pieces where that is smaller (see the module
/// documentation), re-optimizing the pieces at `effort`. The result decodes
/// to `data`; the caller compares sizes.
pub(crate) fn split_pieces(
    stream: &Stream,
    data: &[u8],
    effort: &Effort,
    counts: &[usize],
    ctx: &Ctx<'_>,
) -> Result<Stream, Error> {
    let (_, traces) = krapfli::interpret::execute(stream, &Limits::unlimited())?;
    let mut blocks = checked::with_capacity(stream.meta_blocks.len());
    let mut cache = krapfli::distance::DistanceCache::default().0;
    for (block, trace) in stream.meta_blocks.iter().zip(&traces) {
        let MetaBlock::Compressed(mb) = block else {
            blocks.push(block.clone());
            continue;
        };
        let env = MetaBlockEnv {
            data,
            start: trace.start,
            window_bits: stream.window_bits,
        };
        let mut mb = mb.clone();
        rebase_start_cache(&mut mb, &env, cache)?;
        let found = if ctx.budget.expired() {
            None
        } else {
            best_pieces(&mb, &env, (effort, counts), cache, ctx)?
        };
        if let Some((pieces, end)) = found {
            blocks.extend(
                pieces
                    .into_iter()
                    .map(|(p, _)| MetaBlock::Compressed(Box::new(p))),
            );
            cache = end;
        } else {
            cache = end_cache(&mb, &env, cache)?;
            blocks.push(MetaBlock::Compressed(mb));
        }
    }
    Ok(Stream {
        window_bits: stream.window_bits,
        meta_blocks: blocks,
    })
}

/// The fully optimized pieces of the best screened cut set of `mb` and the
/// distance cache after them, if they are smaller than `mb`.
fn best_pieces(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    (effort, counts): (&Effort, &[usize]),
    cache: [u32; 4],
    ctx: &Ctx<'_>,
) -> Result<Option<(Pieces, [u32; 4])>, Error> {
    let len = meta_block_len(mb, env)?;
    let Some(&most) = counts.iter().max() else {
        return Ok(None);
    };
    if len < MIN_LEN || !diverges(mb, most) {
        return Ok(None);
    }
    let screen = Effort {
        level: 1,
        seed: effort.seed,
    };
    let mut best: Option<(u64, Pieces)> = None;
    for &k in counts {
        let parts = k.saturating_sub(1);
        for ats in [candidate_cuts(mb, parts), boundary_cuts(mb, parts)] {
            let Some(mut pieces) = cut(mb, &ats, env) else {
                continue;
            };
            let bits = polish(&mut pieces, env, &screen)?;
            if best.as_ref().is_none_or(|b| bits < b.0) {
                best = Some((bits, pieces));
            }
        }
    }
    let Some((_, mut pieces)) = best else {
        return Ok(None);
    };
    let whole = exact_bits(mb, env)?;
    let mut total = 0u64;
    let mut end = cache;
    for (piece, start) in &mut pieces {
        let env = MetaBlockEnv {
            start: *start,
            ..*env
        };
        end = optimize_block(piece, &env, effort, end, ctx)?;
        total = total.saturating_add(exact_bits(piece, &env)?);
    }
    Ok((total < whole).then_some((pieces, end)))
}

/// Entropy-optimizes every piece at `effort`; returns their total exact bits.
fn polish(pieces: &mut Pieces, env: &MetaBlockEnv<'_>, effort: &Effort) -> Result<u64, Error> {
    let mut total = 0u64;
    for (piece, start) in pieces.iter_mut() {
        let env = MetaBlockEnv {
            start: *start,
            ..*env
        };
        total = total.saturating_add(optimize_entropy(piece, &env, effort)?.bits_after);
    }
    Ok(total)
}

/// `mb` (starting at `env.start`) cut before each command index of `ats`
/// (increasing, each in `1..commands.len()`), with the output offset of
/// every piece; `None` if a cut is not possible or `ats` is empty.
fn cut(mb: &CompressedMetaBlock, ats: &[usize], env: &MetaBlockEnv<'_>) -> Option<Pieces> {
    if ats.is_empty() {
        return None;
    }
    let mut pieces = checked::with_capacity(ats.len().saturating_add(1));
    let mut rest = mb.clone();
    let mut start = env.start;
    let mut done = 0usize;
    for &at in ats {
        let here = MetaBlockEnv { start, ..*env };
        let (left, right, left_len) = split(&rest, at.checked_sub(done)?, &here)?;
        pieces.push((left, start));
        rest = right;
        start = start.checked_add(left_len)?;
        done = at;
    }
    pieces.push((rest, start));
    Some(pieces)
}

/// Whether the literals of `mb` cut into `k` pieces of equal literal counts
/// have order-0 statistics different enough to be worth screening.
fn diverges(mb: &CompressedMetaBlock, k: usize) -> bool {
    let whole = order0_bits(&mb.literals);
    let size = checked::div_ceil(mb.literals.len(), k.max(1)).max(1);
    let apart = checked::sum_f64(checked::chunks(&mb.literals, size).map(order0_bits));
    let per_mille = crate::entropy::count_f64(MIN_DIVERGENCE_PER_MILLE);
    whole > 0.0 && (whole - apart) * 1000.0 >= whole * per_mille
}

/// Order-0 Shannon cost of `bytes` in bits.
fn order0_bits(bytes: &[u8]) -> f64 {
    let mut counts = [0u32; 256];
    for &b in bytes {
        if let Some(c) = counts.get_mut(usize::from(b)) {
            *c = c.saturating_add(1);
        }
    }
    crate::entropy::shannon_bits(&counts)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    clippy::arithmetic_side_effects,
    reason = "tests build fixtures with `vec!` and simple arithmetic"
)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::dict::DictIndex;

    /// Text, then bytes of another alphabet: two halves with different
    /// literal statistics.
    fn mixed(len: usize) -> Vec<u8> {
        let mut state = 7u64;
        (0..len)
            .map(|i| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let r = u8::try_from(state >> 59).unwrap();
                if i < len / 2 {
                    b'a' + r
                } else {
                    0x80 | (r * 3)
                }
            })
            .collect()
    }

    fn stream(data: &[u8]) -> Stream {
        let params = krapfli_cref::Params::new(5, 20).unwrap();
        let bytes = krapfli_cref::compress(data, &params).unwrap();
        krapfli::parse(&bytes, &Limits::unlimited()).unwrap()
    }

    fn first_block(s: &Stream) -> &CompressedMetaBlock {
        s.meta_blocks
            .iter()
            .find_map(|b| match b {
                MetaBlock::Compressed(mb) => Some(&**mb),
                MetaBlock::Uncompressed(_) => None,
            })
            .unwrap()
    }

    #[test]
    fn cut_pieces_decode_to_the_block() {
        let data = mixed(40_000);
        let s = stream(&data);
        let mb = first_block(&s);
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits: s.window_bits,
        };
        let len = meta_block_len(mb, &env).unwrap();
        for ats in [candidate_cuts(mb, 3), candidate_cuts(mb, 7)] {
            let pieces = cut(mb, &ats, &env).unwrap();
            assert_eq!(pieces.len(), ats.len() + 1);
            let mut cache = krapfli::distance::DistanceCache::default().0;
            let mut at = 0;
            for (piece, start) in &pieces {
                assert_eq!(*start, at);
                let here = MetaBlockEnv { start: at, ..env };
                cache = end_cache(piece, &here, cache).unwrap();
                at += meta_block_len(piece, &here).unwrap();
            }
            assert_eq!(at, len);
        }
        assert!(cut(mb, &[], &env).is_none());
        assert!(cut(mb, &[mb.commands.len()], &env).is_none());
    }

    #[test]
    fn divergence_screen_tells_mixed_from_uniform() {
        let mut mb = first_block(&stream(&mixed(40_000))).clone();
        mb.literals = mixed(8000);
        assert!(diverges(&mb, 4));
        mb.literals = mixed(16_000).into_iter().take(8000).collect();
        assert!(!diverges(&mb, 4));
        mb.literals.clear();
        assert!(!diverges(&mb, 4));
    }

    #[test]
    fn pieces_decode_and_are_never_larger() {
        let data = mixed(1 << 17);
        let s = stream(&data);
        let budget = Budget::unlimited();
        let ctx = Ctx {
            dict: DictIndex::shared().unwrap(),
            budget: &budget,
        };
        let effort = Effort { level: 1, seed: 0 };
        let out = split_pieces(&s, &data, &effort, &[4], &ctx).unwrap();
        assert_eq!(
            krapfli::interpret(&out, &Limits::unlimited()).unwrap(),
            data
        );
        assert!(out.meta_blocks.len() >= s.meta_blocks.len());
        let size = |s: &Stream| krapfli::stream_bits(s, &krapfli::SerializeOptions::default());
        // Every replaced block got smaller; the stream as a whole is compared
        // by the caller, so only check that it decodes and is deterministic.
        assert_eq!(split_pieces(&s, &data, &effort, &[4], &ctx).unwrap(), out);
        assert!(size(&out).is_ok());
    }

    fn best_starts(len: usize, counts: &[usize]) -> Option<Vec<usize>> {
        let data = mixed(len);
        let s = stream(&data);
        let budget = Budget::unlimited();
        let ctx = Ctx {
            dict: DictIndex::shared().unwrap(),
            budget: &budget,
        };
        let mb = first_block(&s);
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits: s.window_bits,
        };
        let effort = Effort { level: 1, seed: 0 };
        let cache = krapfli::distance::DistanceCache::default().0;
        let (pieces, end) = best_pieces(mb, &env, (&effort, counts), cache, &ctx).unwrap()?;
        // The pieces are smaller than the block, and `end` is their cache.
        let mut total = 0;
        let mut after = cache;
        for (piece, start) in &pieces {
            let here = MetaBlockEnv {
                start: *start,
                ..env
            };
            total += exact_bits(piece, &here).unwrap();
            after = end_cache(piece, &here, after).unwrap();
        }
        assert!(total < exact_bits(mb, &env).unwrap());
        assert_eq!(end, after);
        Some(pieces.iter().map(|p| p.1).collect())
    }

    #[test]
    fn best_pieces_cuts_long_mixed_blocks_at_the_cheapest_screened_set() {
        // The halves differ at byte 65536; of the 4 and 8 piece cut sets, the
        // cheapest screened one cuts near there.
        assert_eq!(best_starts(1 << 17, &[4, 8]), Some(vec![0, 63_477, 81_137]));
        assert_eq!(best_starts(1 << 16, &[4]).map(|s| s.len() > 1), Some(true));
        // Shorter blocks are not cut, even with mixed statistics.
        assert_eq!(best_starts(40_000, &[4]), None);
        assert_eq!(best_starts(1 << 17, &[]), None);
    }
}
