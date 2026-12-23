// SPDX-License-Identifier: MIT
//! Producing, verifying, and deduplicating the seed streams.

use super::workers::map;
use super::{Run, Slot, Status};
use crate::EncodeError;
use crate::seeds::{Derive, Role, produce};
use crate::window;
use krapfli::parse_with_output;
use std::time::{Duration, Instant};

/// A produced seed: the verified stream, or why there is none.
struct Produced {
    raw: Result<Vec<u8>, Status>,
    derived: bool,
    elapsed: Duration,
}

/// Produces every seed: those that need the encoder in parallel, then those
/// derived from the stock seed, then (in parallel) the derived ones that
/// could not be derived but may run the encoder.
pub(super) fn produce_all(run: &Run<'_>, slots: &mut [Slot]) -> Result<(), EncodeError> {
    let seeds = run.cfg.seeds;
    let direct: Vec<usize> = (0..seeds.len())
        .filter(|&i| seeds.get(i).is_some_and(|s| s.derive == Derive::Never))
        .collect();
    let threads = run.cfg.threads;
    let encode = |list: &[usize]| {
        map(list.len(), threads, |k| {
            list.get(k).map_or_else(
                || skipped(Status::Failed("no such seed".to_string())),
                |&i| encode_one(run, i),
            )
        })
    };
    store(slots, &direct, encode(&direct)?);
    let stock = stock_stream(slots);
    let mut fallback = Vec::new();
    for (i, seed) in seeds.iter().enumerate() {
        let Derive::Window { encode } = seed.derive else {
            continue;
        };
        let started = Instant::now();
        // Deriving is cheap, so it runs even past the deadline.
        let derived = stock.as_ref().and_then(|s| derive(run, s, &seed.kind));
        let produced = match derived {
            Some(raw) => Produced {
                raw: Ok(raw),
                derived: true,
                elapsed: started.elapsed(),
            },
            None if encode => {
                fallback.push(i);
                continue;
            }
            None => skipped(Status::Skipped(
                "not derivable from the stock seed; effort 1 does not run the encoder twice",
            )),
        };
        store(slots, &[i], Vec::from([produced]));
    }
    store(slots, &fallback, encode(&fallback)?);
    Ok(())
}

fn skipped(status: Status) -> Produced {
    Produced {
        raw: Err(status),
        derived: false,
        elapsed: Duration::ZERO,
    }
}

fn store(slots: &mut [Slot], indices: &[usize], produced: Vec<Produced>) {
    for (&i, p) in indices.iter().zip(produced) {
        let Some(slot) = slots.get_mut(i) else {
            continue;
        };
        slot.report.elapsed = slot.report.elapsed.saturating_add(p.elapsed);
        slot.report.derived = p.derived;
        match p.raw {
            Ok(raw) => {
                slot.report.seed_bytes = Some(raw.len());
                slot.raw = Some(raw);
            }
            Err(status) => slot.report.status = status,
        }
    }
}

/// The verified stock seed stream, if it was produced.
fn stock_stream(slots: &[Slot]) -> Option<Vec<u8>> {
    slots
        .iter()
        .find(|s| s.report.role == Role::StockCli)?
        .raw
        .clone()
}

/// The seed of `kind` derived from the stock stream by rewriting its window
/// header (see [`window::derive`]).
fn derive(run: &Run<'_>, stock: &[u8], kind: &crate::seeds::SeedKind) -> Option<Vec<u8>> {
    window::derive(stock, kind.lgwin()?, run.cfg.data, &run.limits())
}

/// Runs the encoder (or copies the original) for seed `index` and verifies it.
/// Seed 0 is the guarantee baseline and always runs, even past the deadline.
fn encode_one(run: &Run<'_>, index: usize) -> Produced {
    let Some(seed) = run.cfg.seeds.get(index) else {
        return skipped(Status::Failed("no such seed".to_string()));
    };
    if index > 0 && run.expired() {
        return skipped(Status::SkippedTimeLimit);
    }
    let started = Instant::now();
    let raw = produce(&seed.kind, run.cfg.data, run.cfg.original)
        .map_err(Status::Failed)
        .and_then(|raw| match parse_with_output(&raw, &run.limits()) {
            Ok((_, out)) if out == run.cfg.data => Ok(raw),
            Ok(_) => Err(Status::Failed(
                "seed stream rejected: decoded bytes differ from the input".to_string(),
            )),
            Err(e) => Err(Status::Failed(format!(
                "seed stream rejected: does not decode: {e}"
            ))),
        });
    Produced {
        raw,
        derived: false,
        elapsed: started.elapsed(),
    }
}

/// Marks each optimized seed whose stream equals an earlier optimized seed's
/// up to the window header, when both windows cover the input: optimizing it
/// again would repeat the same work.
pub(super) fn dedupe(run: &Run<'_>, slots: &mut [Slot]) {
    let len = run.cfg.data.len();
    let covers = |raw: &[u8]| {
        window::Header::read(raw).is_some_and(|h| {
            1usize
                .checked_shl(u32::from(h.lgwin))
                .is_some_and(|w| w.saturating_sub(16) >= len)
        })
    };
    let mut seen: Vec<(u64, Vec<u8>, usize)> = Vec::new();
    for (i, slot) in slots.iter_mut().enumerate() {
        let optimized = run.cfg.seeds.get(i).is_some_and(|s| s.optimize);
        let Some(raw) = slot.raw.as_deref().filter(|r| optimized && covers(r)) else {
            continue;
        };
        let Some(body) = window::body(raw) else {
            continue;
        };
        let hash = window::body_hash(&body);
        if let Some((_, _, first)) = seen.iter().find(|(h, b, _)| *h == hash && *b == body) {
            slot.report.duplicate_of = Some(*first);
        } else {
            seen.push((hash, body, i));
        }
    }
}
