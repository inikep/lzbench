// SPDX-License-Identifier: MIT
//! Screening every distinct seed at level 1, then the full tier chain on the
//! best seed of each seed group.

use super::workers::{lock, map};
use super::{Run, Slot};
use crate::EncodeError;
use crate::seeds::BASIN_GROUP;
use krapfli::ir::Stream;
use krapfli::{SerializeOptions, parse, serialize, serialize_with};
use krapfli_opt::{Effort, optimize_stream_with_options, tier_chain};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The seed groups (see [`crate::seeds::Seed::group`]) that can hold a
/// finalist, in increasing order.
const GROUPS: [u32; 4] = [5, BASIN_GROUP, 100, 1000];

/// A seed is screened only if its stream is at most this many parts per
/// thousand larger than the smallest seed stream of its group and the groups
/// below (so the choice does not depend on the effort).
const SCREEN_MARGIN_PER_MILLE: usize = 10;

/// The seed group preset of `level`: 1, 5 (levels 2 to 5), 10 (levels 6
/// to 10), 100, or 1000.
fn preset(level: u32) -> u32 {
    match level {
        0..=1 => 1,
        2..=5 => 5,
        6..=10 => BASIN_GROUP,
        11..=100 => 100,
        _ => 1000,
    }
}

/// A screened stream: its size, seed index, and the optimized IR.
type Entry = (usize, usize, Arc<Stream>);

/// The best screened stream of each group, kept for the full effort.
pub(super) struct Kept {
    best: Vec<(u32, Option<Entry>)>,
}

impl Kept {
    fn new(level: u32) -> Self {
        let top = preset(level);
        let best = GROUPS
            .iter()
            .filter(|&&g| g <= top)
            .map(|&g| (g, None))
            .collect();
        Self { best }
    }

    /// Offers the screened stream of seed `index` (in seed group `group`).
    /// The kept set depends only on the offers, not on their order.
    fn offer(&mut self, group: u32, entry: &Entry) {
        for (g, best) in &mut self.best {
            let better = best
                .as_ref()
                .is_none_or(|(len, i, _)| (entry.0, entry.1) < (*len, *i));
            if group <= *g && better {
                *best = Some((entry.0, entry.1, Arc::clone(&entry.2)));
            }
        }
    }

    /// The distinct finalists in seed order, each with the highest group it
    /// is the best of.
    fn finalists(self) -> Vec<(usize, (u32, Arc<Stream>))> {
        let by_index: BTreeMap<usize, (u32, Arc<Stream>)> = self
            .best
            .into_iter()
            .filter_map(|(group, entry)| entry.map(|(_, index, stream)| (index, (group, stream))))
            .collect();
        by_index.into_iter().collect()
    }
}

/// The outcome of optimizing one seed.
struct Outcome {
    best: Option<Vec<u8>>,
    screened: Option<usize>,
    note: Option<String>,
    elapsed: Duration,
}

/// Runs the level-1 tier on every distinct optimized seed and returns the
/// best screened stream of each seed group up to the effort.
pub(super) fn screen(run: &Run<'_>, slots: &mut [Slot]) -> Result<Kept, EncodeError> {
    let list = screened(run, slots);
    let kept = Mutex::new(Kept::new(run.cfg.effort.level));
    let raws: Vec<Option<&[u8]>> = list
        .iter()
        .map(|&i| slots.get(i).and_then(|s| s.raw.as_deref()))
        .collect();
    run.share_threads(list.len());
    let outcomes = map(list.len(), run.cfg.threads, |k| {
        let (Some(&index), Some(Some(raw))) = (list.get(k), raws.get(k)) else {
            return None;
        };
        let group = run.cfg.seeds.get(index).map_or(u32::MAX, |s| s.group);
        Some(screen_one(run, raw, (index, group), &kept))
    })?;
    for (&i, outcome) in list.iter().zip(outcomes) {
        if let (Some(slot), Some(o)) = (slots.get_mut(i), outcome) {
            apply(slot, o);
        }
    }
    Ok(kept
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner))
}

/// The seeds to screen: optimized, produced, not a duplicate, and not much
/// larger than the smallest seed stream of the groups up to their own (basin
/// seeds are screened whatever their size; see [`BASIN_GROUP`]).
fn screened(run: &Run<'_>, slots: &mut [Slot]) -> Vec<usize> {
    let seeds = run.cfg.seeds;
    let candidates: Vec<(usize, u32, usize)> = slots
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| {
            let seed = seeds.get(i).filter(|s| s.optimize)?;
            let raw = slot.raw.as_ref()?;
            Some((i, seed.group, raw.len()))
        })
        .collect();
    let mut list = Vec::new();
    for &(i, group, len) in &candidates {
        let smallest = candidates
            .iter()
            .filter(|c| c.1 <= group)
            .map(|c| c.2)
            .min()
            .unwrap_or(len);
        let limit =
            smallest.saturating_add((smallest / 1000).saturating_mul(SCREEN_MARGIN_PER_MILLE));
        let Some(slot) = slots.get_mut(i) else {
            continue;
        };
        if slot.report.duplicate_of.is_some() {
            continue;
        }
        if len > limit && group != BASIN_GROUP {
            slot.report.note = Some("not optimized: seed stream more than 1% larger".to_string());
        } else {
            list.push(i);
        }
    }
    list
}

fn apply(slot: &mut Slot, o: Outcome) {
    slot.report.elapsed = slot.report.elapsed.saturating_add(o.elapsed);
    if o.screened.is_some() {
        slot.report.screened_bytes = o.screened;
    }
    if o.note.is_some() {
        slot.report.note = o.note;
    }
    if let Some(bytes) = o.best {
        slot.offer(bytes);
    }
}

fn screen_one(
    run: &Run<'_>,
    raw: &[u8],
    (index, group): (usize, u32),
    kept: &Mutex<Kept>,
) -> Outcome {
    let started = Instant::now();
    let mut out = Outcome {
        best: None,
        screened: None,
        note: None,
        elapsed: Duration::ZERO,
    };
    if !run.expired() {
        match parse(raw, &run.limits()) {
            Ok(stream) => {
                let effort = Effort {
                    level: 1,
                    seed: run.cfg.effort.seed,
                };
                if let Some((bytes, stream)) = stage(run, &stream, &effort, &mut out.note) {
                    let len = bytes.as_ref().map_or(raw.len(), Vec::len);
                    out.screened = Some(len);
                    out.best = bytes.filter(|b| b.len() < raw.len());
                    lock(kept).offer(group, &(len, index, Arc::new(stream)));
                }
            }
            Err(e) => out.note = Some(format!("seed stream not parseable: {e}")),
        }
    }
    out.elapsed = started.elapsed();
    out
}

/// Runs the tier of `effort` on `stream`; returns the verified serialization
/// of the result (`None` if none verified) and the result. Failures become
/// `note`.
fn stage(
    run: &Run<'_>,
    stream: &Stream,
    effort: &Effort,
    note: &mut Option<String>,
) -> Option<(Option<Vec<u8>>, Stream)> {
    match optimize_stream_with_options(stream, run.cfg.data, effort, &run.optimizer_options()) {
        Ok(opt) => {
            if opt.stopped {
                run.expired();
            }
            let bytes = serialize_verified(run, &opt.stream, note);
            Some((bytes, opt.stream))
        }
        Err(e) => {
            *note = Some(format!("optimizer failed: {e}"));
            None
        }
    }
}

/// The strongest serialization of `stream` that verifies, else the default
/// one; failures become `note`.
fn serialize_verified(
    run: &Run<'_>,
    stream: &Stream,
    note: &mut Option<String>,
) -> Option<Vec<u8>> {
    let strongest = serialize_with(stream, &SerializeOptions::strongest())
        .map_err(|e| format!("serializer failed: {e}"))
        .and_then(|b| run.verify(&b).map(|()| b));
    match strongest {
        Ok(bytes) => Some(bytes),
        Err(first) => {
            let plain = serialize(stream)
                .map_err(|e| format!("serializer failed: {e}"))
                .and_then(|b| run.verify(&b).map(|()| b));
            *note = Some(format!("optimized stream rejected: {first}"));
            plain.ok()
        }
    }
}

/// Runs the tiers after level 1 on each finalist, one tier at a time, then
/// the extra passes of the top tier; every verified result is a candidate.
///
/// The finalist of the top group runs the whole chain. A finalist that is
/// only the best of a lower group stops at that group's tier: that is what
/// the lower effort preset would have produced from it, so a higher preset
/// is still never larger than a lower one, without a second full chain.
pub(super) fn full_effort(
    run: &Run<'_>,
    slots: &mut [Slot],
    kept: Kept,
) -> Result<(), EncodeError> {
    let level = run.cfg.effort.level;
    if level <= 1 {
        return Ok(());
    }
    let finalists = kept.finalists();
    run.share_threads(finalists.len());
    let outcomes = map(finalists.len(), run.cfg.threads, |k| {
        finalists
            .get(k)
            .map(|(_, (group, stream))| chain(run, stream, level.min(*group)))
    })?;
    for ((index, _), outcome) in finalists.iter().zip(outcomes) {
        if let (Some(slot), Some(o)) = (slots.get_mut(*index), outcome) {
            slot.report.finalist = true;
            apply(slot, o);
        }
    }
    Ok(())
}

/// The tiers after level 1 up to `level` on `screened`, then the extra
/// passes if `level` is the level of the run.
fn chain(run: &Run<'_>, screened: &Stream, level: u32) -> Outcome {
    let started = Instant::now();
    let mut out = Outcome {
        best: None,
        screened: None,
        note: None,
        elapsed: Duration::ZERO,
    };
    let mut current = screened.clone();
    let extra = if level == run.cfg.effort.level {
        run.cfg.iterations
    } else {
        1
    };
    let efforts = tier_chain(level)
        .into_iter()
        .skip(1)
        .map(|l| (l, run.cfg.effort.seed))
        .chain((1..extra).map(|pass| (level, run.cfg.effort.seed.wrapping_add(u64::from(pass)))));
    let tiers = tier_chain(level).len().saturating_sub(1);
    for (step, (stage_level, seed)) in efforts.enumerate() {
        if run.expired() {
            break;
        }
        let before = out.best.as_ref().map_or(usize::MAX, Vec::len);
        let effort = Effort {
            level: stage_level,
            seed,
        };
        let Some((bytes, next)) = stage(run, &current, &effort, &mut out.note) else {
            break;
        };
        if let Some(b) = bytes.filter(|b| b.len() < before) {
            out.best = Some(b);
        }
        current = next;
        // Extra passes stop at the first one without a gain.
        if step >= tiers && out.best.as_ref().map_or(usize::MAX, Vec::len) >= before {
            break;
        }
    }
    out.elapsed = started.elapsed();
    out
}

#[cfg(test)]
mod tests;
