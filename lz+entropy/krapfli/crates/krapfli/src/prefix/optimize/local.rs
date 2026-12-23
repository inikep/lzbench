// SPDX-License-Identifier: MIT
//! Local search over code lengths (see the parent module). Moves are scored
//! incrementally (see [`score`]).

use super::weight;
use crate::checked;
use crate::prefix::MAX_CODE_LEN;
use crate::prefix::rle::{RunCoster, TokenCosts};
use crate::prefix::work::Work;
use std::collections::{HashSet, VecDeque};

mod score;
use score::{Runs, Span};

/// Move attempts per search round, in passes over all symbols.
const PASSES: usize = 8;
/// Window widths of the flatten move.
const FLATTEN_WIDTHS: [usize; 5] = [3, 5, 8, 12, 16];
/// Compensating symbols tried per Kraft chunk.
const CANDIDATES: usize = 3;
/// Nesting of chunk splitting when no single symbol can compensate.
const MAX_SPLIT: u8 = 3;
/// Bits a Kraft repair may save beyond the data bound of
/// [`Search::repair_saving`] (it also changes the run-length parse). A
/// flatten move whose score before the repair is not below that saving plus
/// this allowance is skipped: on the evaluation streams no such move
/// improved with an allowance of 8, so the bound loses nothing measurable
/// while it skips most flatten moves without repairing them.
const PRUNE_SLACK: i64 = 8;

/// Adds `k` to the work list unless it is already there.
fn enqueue(queue: &mut VecDeque<usize>, queued: &mut [bool], k: usize) {
    if let Some(q) = queued.get_mut(k).filter(|q| !**q) {
        *q = true;
        queue.push_back(k);
    }
}

/// Local search state.
pub(super) struct Search<'a, 'w> {
    hist: &'a [u32],
    /// Working lengths (the accepted lengths plus a tentative move).
    len: Vec<u8>,
    /// Accepted lengths.
    base: Vec<u8>,
    runs: Runs,
    coster: RunCoster,
    /// Symbols with a non-zero length, per length, by increasing count.
    by_len: Vec<Vec<usize>>,
    /// Reused buffer of changed positions.
    scratch: Vec<usize>,
    /// Scoring windows of the last [`Search::prepare`].
    spans: Vec<Span>,
    /// The score of the changes made so far by a compensation, once known.
    pending: Option<i64>,
    /// Flatten moves tried since the last accepted move, as (length, first
    /// changed position, last changed position); they would fail again.
    tried: HashSet<(u8, usize, usize)>,
    work: &'w mut Work,
}

impl<'a, 'w> Search<'a, 'w> {
    pub(super) fn new(
        hist: &'a [u32],
        len: Vec<u8>,
        costs: &TokenCosts,
        work: &'w mut Work,
    ) -> Self {
        let mut s = Self {
            hist,
            base: Vec::new(),
            len,
            runs: Runs::default(),
            coster: RunCoster::new(costs),
            by_len: Vec::new(),
            scratch: Vec::new(),
            spans: Vec::new(),
            pending: None,
            tried: HashSet::new(),
            work,
        };
        s.accept();
        s
    }

    fn count(&self, i: usize) -> i64 {
        i64::from(self.hist.get(i).copied().unwrap_or(0))
    }

    fn rebuild_lists(&mut self) {
        // One list per code length 0..=MAX_CODE_LEN.
        let mut lists: Vec<Vec<usize>> = Vec::from([const { Vec::new() }; 16]);
        for (i, &l) in self.len.iter().enumerate() {
            if let Some(list) = lists.get_mut(usize::from(l))
                && l != 0
            {
                list.push(i);
            }
        }
        for list in &mut lists {
            checked::sort_by_key(list, |&i| self.hist.get(i).copied().unwrap_or(0));
        }
        self.by_len = lists;
    }

    /// Tries moves from a work list until none improves or the work budget
    /// runs out; returns the lengths, or `None` if an allocation fails.
    pub(super) fn run(mut self) -> Option<Vec<u8>> {
        let end = self
            .len
            .iter()
            .rposition(|&l| l != 0)
            .map_or(0, |p| p.saturating_add(1));
        let mut queue: VecDeque<usize> = (0..end).collect();
        let mut queued = checked::filled(end, true)?;
        let mut budget = end.saturating_mul(PASSES);
        while let Some(i) = queue.pop_front() {
            if let Some(q) = queued.get_mut(i) {
                *q = false;
            }
            budget = match budget.checked_sub(1) {
                Some(b) if !self.work.exhausted() => b,
                _ => break,
            };
            let single = self
                .targets(i)
                .into_iter()
                .find_map(|t| self.try_move(i, t));
            let Some(changed) = single.or_else(|| self.try_flatten(i, end)) else {
                continue;
            };
            let near = changed
                .iter()
                .flat_map(|&j| j.saturating_sub(1)..j.saturating_add(2).min(end));
            for k in near {
                enqueue(&mut queue, &mut queued, k);
            }
        }
        Some(self.base)
    }

    /// Lengths worth trying for symbol `i`.
    fn targets(&self, i: usize) -> Vec<u8> {
        let li = self.len.get(i).copied().unwrap_or(0);
        let used = self.count(i) != 0;
        let mut out: Vec<u8> = checked::with_capacity(4);
        let left = i.checked_sub(1).and_then(|j| self.len.get(j)).copied();
        let right = self.len.get(i.saturating_add(1)).copied();
        let around = [left, right];
        let steps = if li == 0 {
            [None, None]
        } else {
            [li.checked_sub(1), li.checked_add(1)]
        };
        for t in around.into_iter().chain(steps).flatten() {
            let ok = t != li && t <= MAX_CODE_LEN && (t != 0 || !used);
            if ok && !out.contains(&t) {
                out.push(t);
            }
        }
        if !used && li != 0 && !out.contains(&0) {
            out.push(0);
        }
        out
    }

    /// Sets `len[i] = t`, restores the Kraft sum, and keeps the change if the
    /// objective improves.
    fn try_move(&mut self, i: usize, t: u8) -> Option<Vec<usize>> {
        let old = self.len.get(i).copied()?;
        let mut undo = Vec::from([(i, old)]);
        self.set(i, t);
        let delta = weight(t).saturating_sub(weight(old));
        self.keep_if_better(delta, &mut undo)
    }

    /// Restores the Kraft sum after the changes in `undo` (which moved it by
    /// `delta`), then accepts them if the objective improves, else undoes them.
    fn keep_if_better(&mut self, delta: i64, undo: &mut Vec<(usize, u8)>) -> Option<Vec<usize>> {
        if self.compensate(delta, undo) {
            let changed: Vec<usize> = undo.iter().map(|&(j, _)| j).collect();
            let score = match self.pending {
                Some(v) => v,
                None => self.delta(&changed),
            };
            if score < 0 {
                self.accept();
                return Some(changed);
            }
        }
        for &(j, l) in undo.iter().rev() {
            self.set(j, l);
        }
        None
    }

    /// Gives the symbols after `i` (within a short window) the length of
    /// `i`, restores the Kraft sum, and keeps the best improving window.
    fn try_flatten(&mut self, i: usize, end: usize) -> Option<Vec<usize>> {
        let v = self.len.get(i).copied().filter(|&v| v != 0)?;
        let windows: Vec<(usize, usize)> = FLATTEN_WIDTHS
            .iter()
            .flat_map(|&width| {
                let right = (i, i.saturating_add(width).min(end));
                let left = (
                    i.saturating_add(1).saturating_sub(width),
                    i.saturating_add(1),
                );
                [right, left]
            })
            .collect();
        windows.into_iter().find_map(|w| self.try_window(v, w))
    }

    /// Sets every length in `lo..hi` to `v`, restores the Kraft sum, and
    /// keeps the change if it improves the objective. Windows tried since
    /// the last accepted move, and windows whose score before the Kraft
    /// repair leaves no room for an improvement (see [`PRUNE_SLACK`]), are
    /// skipped.
    fn try_window(&mut self, v: u8, (lo, hi): (usize, usize)) -> Option<Vec<usize>> {
        // The lengths in the window that differ from `v` are exactly those in
        // `first..=last` that differ, so this key names the move.
        let window = self.len.get(lo..hi).unwrap_or(&[]);
        let first = lo.saturating_add(window.iter().position(|&l| l != v)?);
        let last = lo.saturating_add(window.iter().rposition(|&l| l != v)?);
        if last == first || !self.tried.insert((v, first, last)) {
            return None;
        }
        let (mut kraft, mut data) = (0i64, 0i64);
        for j in first..=last {
            let old = self.len.get(j).copied().unwrap_or(0);
            if old != v {
                kraft = kraft.saturating_add(weight(v)).saturating_sub(weight(old));
                let longer = i64::from(v).saturating_sub(i64::from(old));
                data = data.saturating_add(self.count(j).saturating_mul(longer));
            }
        }
        let room = self.repair_saving(kraft).saturating_add(PRUNE_SLACK);
        // The parse of the touched runs can shrink by at most its bits.
        let (a, _) = self.window_start(first);
        let region = self
            .before_at(self.window_end(last))
            .saturating_sub(self.before_at(a));
        let width = u64::try_from(last.saturating_sub(first)).unwrap_or(u64::MAX);
        self.work.charge(width.saturating_add(1));
        if data.saturating_sub(region) >= room {
            return None;
        }
        let mut undo = Vec::new();
        for j in first..=last {
            let old = self.len.get(j).copied().unwrap_or(0);
            if old != v {
                undo.push((j, old));
                self.set(j, v);
            }
        }
        let changed: Vec<usize> = undo.iter().map(|&(j, _)| j).collect();
        if self.delta(&changed) >= room {
            for &(j, l) in undo.iter().rev() {
                self.set(j, l);
            }
            return None;
        }
        self.keep_if_better(kraft, &mut undo)
    }

    /// An estimate of the most data bits a Kraft repair of a change by
    /// `kraft` can save: shortening symbols to fill freed space saves their
    /// counts, and filling used space saves none.
    fn repair_saving(&self, kraft: i64) -> i64 {
        if kraft < 0 {
            self.max_saving(kraft.unsigned_abs())
        } else {
            0
        }
    }

    /// The most data bits that consuming `amount` units of Kraft space by
    /// shortening symbols can save (as [`Search::compensate`] would).
    fn max_saving(&self, amount: u64) -> i64 {
        let top = |m: usize| -> i64 {
            self.by_len
                .get(m)
                .and_then(|l| l.last())
                .map_or(0, |&j| self.count(j))
        };
        let mut total = 0i64;
        for e in 0..=u32::from(MAX_CODE_LEN) {
            if amount.wrapping_shr(e) & 1 == 0 {
                continue;
            }
            let m = 15usize.saturating_sub(usize::try_from(e).unwrap_or(15));
            let best = (0..=usize::from(MAX_SPLIT))
                .map(|d| {
                    top(m.saturating_add(d))
                        .saturating_mul(1i64.wrapping_shl(u32::try_from(d).unwrap_or(0)))
                })
                .max()
                .unwrap_or(0);
            total = total.saturating_add(best);
        }
        total
    }

    fn set(&mut self, i: usize, l: u8) {
        if let Some(slot) = self.len.get_mut(i) {
            *slot = l;
        }
    }

    /// Changes other lengths so the Kraft sum moves by `-delta`.
    /// Fails when it cannot, including for a change of `2^16` or more, which
    /// no set of single length changes of at most `2^15` each repairs here.
    fn compensate(&mut self, delta: i64, undo: &mut Vec<(usize, u8)>) -> bool {
        self.pending = None;
        let free = delta > 0;
        let amount = delta.unsigned_abs();
        if amount.wrapping_shr(16) != 0 {
            return false;
        }
        for e in (0..=u32::from(MAX_CODE_LEN)).rev() {
            if amount.wrapping_shr(e) & 1 == 0 {
                continue;
            }
            let Ok(e) = u8::try_from(e) else {
                return false;
            };
            if !self.chunk(free, e, undo, 0) {
                return false;
            }
        }
        true
    }

    /// Frees (or consumes) `2^e` units of Kraft space with one length change,
    /// or by two half chunks.
    fn chunk(&mut self, free: bool, e: u8, undo: &mut Vec<(usize, u8)>, depth: u8) -> bool {
        let options = self.options(free, e, undo);
        let split_ok = e > 0 && depth < MAX_SPLIT;
        if options.is_empty() {
            return split_ok
                && self.chunk(free, e.saturating_sub(1), undo, depth.saturating_add(1))
                && self.chunk(free, e.saturating_sub(1), undo, depth.saturating_add(1));
        }
        let mut changed: Vec<usize> = undo.iter().map(|&(k, _)| k).collect();
        // Score of the changes so far, and the windows they occupy.
        let so_far = match self.pending {
            Some(v) => {
                let pos = self.prepare(&changed);
                self.scratch = pos;
                v
            }
            None => self.delta(&changed),
        };
        let spans = core::mem::take(&mut self.spans);
        changed.push(0);
        let mut best: Option<(i64, usize, u8)> = None;
        for (j, to) in options {
            let Some(from) = self.len.get(j).copied() else {
                continue;
            };
            if let Some(last) = changed.last_mut() {
                *last = j;
            }
            self.set(j, to);
            let value = if self.joins(&spans, j) {
                self.delta(&changed)
            } else {
                so_far.saturating_add(self.delta(&[j]))
            };
            self.set(j, from);
            if best.is_none_or(|(b, _, _)| value < b) {
                best = Some((value, j, to));
            }
        }
        let Some((value, j, to)) = best else {
            return false;
        };
        undo.push((j, self.len.get(j).copied().unwrap_or(0)));
        self.set(j, to);
        self.pending = Some(value);
        true
    }

    /// True when a change at `j` would share a scoring window with the
    /// changes whose windows are `spans` (see [`Search::delta`]); otherwise
    /// the scores of the two add up.
    fn joins(&self, spans: &[Span], j: usize) -> bool {
        let reach = self.window_end(j);
        spans
            .iter()
            .any(|s| (s.first <= j && j <= s.end) || (j < s.first && s.first <= reach))
    }

    /// Single length changes that move the Kraft sum by `2^e` in the needed
    /// direction: cheapest first, at most [`CANDIDATES`].
    fn options(&self, free: bool, e: u8, undo: &[(usize, u8)]) -> Vec<(usize, u8)> {
        let taken = |j: usize| undo.iter().any(|&(k, _)| k == j);
        let mut out = checked::with_capacity(CANDIDATES.saturating_add(1));
        // Lengthening m -> m + 1 frees 2^(14 - m); shortening m -> m - 1 consumes 2^(15 - m).
        let m = if free {
            14u8.checked_sub(e)
        } else {
            15u8.checked_sub(e)
        };
        let Some(m) = m.filter(|&m| (free && m >= 1) || (!free && m >= 2)) else {
            return out;
        };
        let list = self
            .by_len
            .get(usize::from(m))
            .map_or(&[][..], Vec::as_slice);
        let picks: Box<dyn Iterator<Item = &usize>> = if free {
            Box::new(list.iter())
        } else {
            Box::new(list.iter().rev())
        };
        for &j in picks.filter(|&&j| !taken(j)).take(CANDIDATES) {
            let to = if free {
                m.saturating_add(1)
            } else {
                m.saturating_sub(1)
            };
            out.push((j, to));
        }
        if free {
            self.unused_removal(e, &taken, &mut out);
        }
        out
    }

    /// Removing an unused symbol of length `15 - e` frees `2^e`.
    fn unused_removal(&self, e: u8, taken: &dyn Fn(usize) -> bool, out: &mut Vec<(usize, u8)>) {
        let Some(m) = MAX_CODE_LEN.checked_sub(e).filter(|&m| m >= 1) else {
            return;
        };
        let list = self
            .by_len
            .get(usize::from(m))
            .map_or(&[][..], Vec::as_slice);
        if let Some(&j) = list
            .iter()
            .take_while(|&&j| self.count(j) == 0)
            .find(|&&j| !taken(j))
        {
            out.push((j, 0));
        }
    }
}

#[cfg(test)]
mod tests;
