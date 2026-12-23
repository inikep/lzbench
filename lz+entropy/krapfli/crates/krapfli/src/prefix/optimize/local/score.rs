// SPDX-License-Identifier: MIT
//! Incremental scoring of moves of the local search: the accepted lengths
//! keep their run boundaries and the prefix sums of their optimal run-length
//! parse, so a move costs the runs it touches, not the length of the code.

use super::Search;
use crate::prefix::read::INITIAL_REPEAT_LEN;
use crate::prefix::rle::RunCoster;

/// Run structure of the accepted lengths, indexed by position.
#[derive(Default)]
pub(super) struct Runs {
    /// First position of the run holding each position.
    start: Vec<usize>,
    /// One past the last position of the run holding each position.
    end: Vec<usize>,
    /// Last non-zero length before the run holding each position (8 if none).
    prev: Vec<u8>,
    /// Parse bits of the runs before the run holding each position; one
    /// more entry holds the total (trailing zeros are free).
    before: Vec<i64>,
}

/// A scoring window: changes at sorted positions `from..to` (the first at
/// `first`) are scored together over the lengths up to `end`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Span {
    pub(super) first: usize,
    pub(super) end: usize,
    pub(super) from: usize,
    pub(super) to: usize,
}

/// A run-length parse in progress: the open run and the bits of the closed ones.
struct Parse {
    /// Last non-zero length before the open run.
    prev: u8,
    /// Value and length of the open run.
    run: Option<(u8, usize)>,
    bits: i64,
}

impl Parse {
    /// Appends `count` lengths of `value`.
    fn push(&mut self, coster: &mut RunCoster, value: u8, count: usize) {
        self.run = match self.run {
            Some((v, n)) if v == value => Some((v, n.saturating_add(count))),
            Some(open) => {
                self.close(coster, open);
                Some((value, count))
            }
            None => Some((value, count)),
        };
    }

    fn close(&mut self, coster: &mut RunCoster, (value, count): (u8, usize)) {
        let bits = coster.run(value, count, self.prev);
        self.bits = self.bits.saturating_add(i64::from(bits));
        if value != 0 {
            self.prev = value;
        }
    }

    /// The parse bits; a trailing zero run is free.
    fn finish(mut self, coster: &mut RunCoster) -> i64 {
        if let Some(open) = self.run.take().filter(|&(v, _)| v != 0) {
            self.close(coster, open);
        }
        self.bits
    }
}

impl Search<'_, '_> {
    /// Makes the working lengths the accepted ones.
    pub(super) fn accept(&mut self) {
        self.base.clone_from(&self.len);
        self.tried.clear();
        let n = self.base.len();
        let body = self
            .base
            .iter()
            .rposition(|&l| l != 0)
            .map_or(0, |p| p.saturating_add(1));
        let r = &mut self.runs;
        for v in [&mut r.start, &mut r.end] {
            v.clear();
        }
        r.prev.clear();
        r.before.clear();
        let (mut last, mut cost, mut i) = (INITIAL_REPEAT_LEN, 0i64, 0usize);
        while let Some(&v) = self.base.get(i) {
            let e = self.base.get(i..).map_or(n, |rest| {
                i.saturating_add(rest.iter().take_while(|&&x| x == v).count())
            });
            for _ in i..e {
                r.start.push(i);
                r.end.push(e);
                r.prev.push(last);
                r.before.push(cost);
            }
            if i < body {
                let bits = self.coster.run(v, e.saturating_sub(i), last);
                cost = cost.saturating_add(i64::from(bits));
            }
            if v != 0 {
                last = v;
            }
            i = e.max(i.saturating_add(1));
        }
        r.before.push(cost);
        self.work.charge(u64::try_from(n).unwrap_or(u64::MAX));
        self.rebuild_lists();
    }

    /// Sorts the distinct positions of `changed` into the scratch buffer and
    /// records their scoring windows in `spans`.
    pub(super) fn prepare(&mut self, changed: &[usize]) -> Vec<usize> {
        let mut pos = core::mem::take(&mut self.scratch);
        pos.clear();
        pos.extend_from_slice(changed);
        pos.sort_unstable();
        pos.dedup();
        self.spans.clear();
        let mut k = 0usize;
        while let Some(&first) = pos.get(k) {
            let mut b = self.window_end(first);
            let from = k;
            k = k.saturating_add(1);
            while let Some(&p) = pos.get(k).filter(|&&p| p <= b) {
                b = self.window_end(p);
                k = k.saturating_add(1);
            }
            self.spans.push(Span {
                first,
                end: b,
                from,
                to: k,
            });
        }
        pos
    }

    /// Change of data plus run-length parse bits from the accepted lengths
    /// to the working lengths, which differ at most at `changed`.
    pub(super) fn delta(&mut self, changed: &[usize]) -> i64 {
        let pos = self.prepare(changed);
        let mut total = 0i64;
        for &j in &pos {
            let now = i64::from(self.len.get(j).copied().unwrap_or(0));
            let was = i64::from(self.base.get(j).copied().unwrap_or(0));
            total = total.saturating_add(self.count(j).saturating_mul(now.saturating_sub(was)));
        }
        for i in 0..self.spans.len() {
            let Some(&span) = self.spans.get(i) else {
                break;
            };
            let (a, prev) = self.window_start(span.first);
            let inside = pos.get(span.from..span.to).unwrap_or(&[]);
            let new = self.window_cost((a, span.end), prev, inside);
            let old = self.before_at(span.end).saturating_sub(self.before_at(a));
            total = total.saturating_add(new).saturating_sub(old);
        }
        self.scratch = pos;
        total
    }

    pub(super) fn before_at(&self, i: usize) -> i64 {
        self.runs.before.get(i).copied().unwrap_or(0)
    }

    /// Parse bits of the working lengths in `from..to` (a run boundary of
    /// both length vectors on each side) after the non-zero length `prev`;
    /// `changed` lists the positions in it where they differ from the
    /// accepted ones, in increasing order. Trailing zeros are free.
    fn window_cost(&mut self, (from, to): (usize, usize), prev: u8, changed: &[usize]) -> i64 {
        let mut pos = from;
        let mut next_change = 0usize;
        let mut parse = Parse {
            prev,
            run: None,
            bits: 0,
        };
        let mut pieces = 0u64;
        while pos < to {
            let next = changed.get(next_change).copied();
            let (value, piece_end) = if next == Some(pos) {
                next_change = next_change.saturating_add(1);
                (
                    self.len.get(pos).copied().unwrap_or(0),
                    pos.saturating_add(1),
                )
            } else {
                let run_end = self.runs.end.get(pos).copied().unwrap_or(to);
                let stop = next.unwrap_or(to).min(to).min(run_end);
                let value = self.base.get(pos).copied().unwrap_or(0);
                (value, stop.max(pos.saturating_add(1)))
            };
            parse.push(&mut self.coster, value, piece_end.saturating_sub(pos));
            pos = piece_end;
            pieces = pieces.saturating_add(1);
        }
        self.work.charge(pieces.saturating_add(1));
        parse.finish(&mut self.coster)
    }

    /// Start of the run holding `p - 1` (a run boundary of both length
    /// vectors when nothing before `p` changed) and the non-zero length before it.
    pub(super) fn window_start(&self, p: usize) -> (usize, u8) {
        let Some(q) = p.checked_sub(1) else {
            return (0, INITIAL_REPEAT_LEN);
        };
        let start = self.runs.start.get(q).copied().unwrap_or(0);
        let prev = self.runs.prev.get(start).copied();
        (start, prev.unwrap_or(INITIAL_REPEAT_LEN))
    }

    /// End of the unchanged run after `p`, extended past one more run if it
    /// is a zero run, so the previous non-zero length there agrees.
    pub(super) fn window_end(&self, p: usize) -> usize {
        let total = self.base.len();
        let run_end = |q: usize| self.runs.end.get(q).copied().unwrap_or(total);
        let q = p.saturating_add(1);
        if q >= total {
            return total;
        }
        let e = run_end(q);
        if e >= total || self.base.get(q).copied() != Some(0) {
            return e;
        }
        run_end(e)
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(clippy::arithmetic_side_effects, clippy::as_conversions)]
mod tests {
    use super::*;
    use crate::prefix::rle::TokenCosts;
    use crate::prefix::work::Work;

    /// The incremental score equals a full re-parse of both length vectors.
    #[test]
    fn incremental_delta_matches_full_parse() {
        let costs: TokenCosts = [3, 4, 4, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 4, 3];
        let mut seed = 7u64;
        let mut next = move |m: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) % m) as usize
        };
        for _ in 0..400 {
            let mut base = Vec::new();
            while base.len() < 120 {
                let v = [0u8, 0, 4, 5, 6, 8][next(6)];
                base.extend(std::iter::repeat_n(v, 1 + next(12)));
            }
            let hist = vec![1u32; base.len()];
            let mut work = Work::unlimited();
            let mut s = Search::new(&hist, base.clone(), &costs, &mut work);
            let changed: Vec<usize> = (0..=next(4)).map(|_| next(base.len() as u64)).collect();
            for &j in &changed {
                s.set(j, [0u8, 4, 5, 7][next(4)]);
            }
            let mut full = RunCoster::new(&costs);
            let parse = |c: &mut RunCoster, l: &[u8]| i64::from(c.sequence(l));
            let data: i64 = changed
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .iter()
                .map(|&&j| i64::from(s.len[j]) - i64::from(base[j]))
                .sum();
            let want = parse(&mut full, &s.len) - parse(&mut full, &base) + data;
            assert_eq!(s.delta(&changed), want);
        }
    }
}
