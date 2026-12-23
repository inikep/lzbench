// SPDX-License-Identifier: MIT
//! Candidate commands at one copy position: explicit matches from the match
//! table, the 16 short distance codes of every start's cache, the implicit
//! last distance, and static dictionary references.

mod dict;
mod live;
mod runs;
mod short;

use super::DictMatch;
use super::codes::{NUM_LEN_CODES, copy_code, distance_context, insert_code, pushed};
use super::dp::DpInput;
use super::frontier::Frontiers;
use super::graph::{Arrival, Graph, KIND_EXPLICIT, Start};
use super::layout::max_distance;
use super::model::LiteralPrefix;

/// What the evaluator reads that changes from segment to segment.
pub(super) struct Segment<'a> {
    /// Match frontiers of the segment's positions.
    pub(super) frontiers: &'a Frontiers<'a>,
    /// Literal costs from the segment's root to its end.
    pub(super) prefix: &'a LiteralPrefix,
    /// End of the segment (relative): copies end at or before it.
    pub(super) hi: usize,
}

/// Per-start values that do not depend on the copy.
#[derive(Debug, Clone, Copy)]
struct Prep<'m> {
    /// Start cost plus the literals up to the copy position.
    base: f64,
    /// Command costs by copy code with an explicit distance.
    explicit: &'m [f64],
    /// Command costs by copy code with the implicit distance.
    implicit: &'m [f64],
}

impl Prep<'_> {
    /// Cost of the command with copy code `cc` (explicit distance), plus `base`.
    #[inline]
    fn explicit_at(&self, cc: usize) -> f64 {
        self.base + self.explicit.get(cc).copied().unwrap_or(f64::INFINITY)
    }

    /// Cost of the command with copy code `cc` (implicit distance), plus `base`.
    #[inline]
    fn implicit_at(&self, cc: usize) -> f64 {
        self.base + self.implicit.get(cc).copied().unwrap_or(f64::INFINITY)
    }
}

/// Endless infinite costs, to pad a cost row.
fn infinite() -> core::iter::Repeat<&'static f64> {
    core::iter::repeat(&f64::INFINITY)
}

/// Lengths a candidate of maximum length `len` is evaluated at: every length up
/// to `cap`, then only the full length.
fn lengths(len: u32, cap: u32) -> impl Iterator<Item = u32> {
    let dense = 2..=len.min(cap);
    let full = (len > cap).then_some(len);
    dense.chain(full)
}

/// Replaces `slot` by `cand` when `cand` is not more expensive.
fn keep_min(slot: &mut (f64, usize), cand: (f64, usize)) {
    if cand.0 <= slot.0 {
        *slot = cand;
    }
}

/// Replaces `slot` by `cand` when `cand` is cheaper.
fn keep_first_min(slot: &mut (f64, usize), cand: (f64, usize)) {
    if cand.0 < slot.0 {
        *slot = cand;
    }
}

/// A short distance code candidate: code, distance, and match length.
#[derive(Debug, Clone, Copy)]
struct Short {
    code: u8,
    dist: u32,
    len: u32,
}

/// Copy-position state and reusable buffers.
pub(super) struct Evaluator<'a> {
    inp: &'a DpInput<'a>,
    seg: &'a Segment<'a>,
    /// Output up to the end of the meta-block.
    data: &'a [u8],
    window: u32,
    cap: u32,
    compare_limit: u32,
    prep: Vec<Prep<'a>>,
    best_a: [(f64, usize); NUM_LEN_CODES],
    front: Vec<(u32, u32)>,
    suffix: Vec<[(f64, usize); 4]>,
    runs: runs::RunTable,
    /// The two bytes at the position (if two remain): every short code
    /// candidate must match them.
    pair: Option<(u8, u8)>,
    hits: Vec<Short>,
    cache_hits: Vec<([u32; 4], (usize, usize))>,
    start_hits: Vec<(usize, usize)>,
    live: Vec<u32>,
    live_ready: bool,
    short_sym: [[f64; 16]; 4],
    sym_ready: bool,
    start_cmd: [(f64, f64); NUM_LEN_CODES],
    dict: Vec<DictMatch>,
    /// Copy code and distance context of every length up to `cap`.
    len_codes: Vec<(u8, u8)>,
    seed_at: usize,
    // Position being evaluated.
    s: usize,
    abs: usize,
    avail: u32,
    max_dist: u32,
    dist_type: u8,
}

impl<'a> Evaluator<'a> {
    pub(super) fn new(
        inp: &'a DpInput<'a>,
        seg: &'a Segment<'a>,
        data: &'a [u8],
        window: u32,
    ) -> Self {
        let cap = inp.params.length_cap.max(2);
        Self {
            inp,
            seg,
            data,
            window,
            cap,
            compare_limit: inp.params.skip_len.max(cap).saturating_add(1),
            prep: Vec::new(),
            best_a: [(f64::INFINITY, 0); NUM_LEN_CODES],
            front: Vec::new(),
            suffix: Vec::new(),
            runs: runs::RunTable::default(),
            pair: None,
            hits: Vec::new(),
            cache_hits: Vec::new(),
            start_hits: Vec::new(),
            live: Vec::new(),
            live_ready: false,
            short_sym: [[f64::INFINITY; 16]; 4],
            sym_ready: false,
            start_cmd: [(f64::INFINITY, f64::INFINITY); NUM_LEN_CODES],
            dict: Vec::new(),
            len_codes: (0..=cap)
                .map(|l| {
                    let cc = u8::try_from(copy_code(l)).unwrap_or(u8::MAX);
                    let ctx = u8::try_from(distance_context(l)).unwrap_or(0);
                    (cc, ctx)
                })
                .collect(),
            seed_at: 0,
            s: 0,
            abs: 0,
            avail: 0,
            max_dist: 0,
            dist_type: 0,
        }
    }

    /// Relaxes every candidate command whose copy starts at `s`; returns the
    /// longest copy length seen.
    pub(super) fn eval(&mut self, graph: &mut Graph, pos: usize, starts: &[Start]) -> u32 {
        let total = self.seg.hi;
        self.s = pos;
        self.abs = self.inp.env.start.saturating_add(pos);
        self.avail = u32::try_from(total.saturating_sub(pos)).unwrap_or(u32::MAX);
        self.max_dist = max_distance(&self.inp.env, self.window, pos);
        self.dist_type = self.inp.lay.dist_type.get(pos).copied().unwrap_or(0);
        self.prepare(starts);
        self.load_frontier();
        self.load_dictionary();
        let need = self
            .front
            .last()
            .map(|f| f.0)
            .into_iter()
            .chain(self.dict.iter().map(|d| d.copy_len))
            .map(copy_code)
            .max();
        if let Some(need) = need {
            self.fill_best(need);
        }
        let short = self.load_short_hits(starts);
        let explicit = self.front.last().map_or(0, |f| f.0);
        self.build_live(graph, explicit.max(short));
        self.explicit(graph, starts);
        self.short_codes(graph, starts);
        let dict = self.dictionary(graph, starts);
        explicit.max(short).max(dict)
    }

    fn prepare(&mut self, starts: &[Start]) {
        self.prep.clear();
        let model = self.inp.model;
        for st in starts {
            let ins_len = u32::try_from(self.s.saturating_sub(st.node)).unwrap_or(u32::MAX);
            let (explicit, implicit) = model.command_rows(st.cmd_type, insert_code(ins_len));
            self.prep.push(Prep {
                base: st.cost + self.seg.prefix.literals(st.node, self.s),
                explicit,
                implicit,
            });
        }
    }

    /// Cheapest start for every copy code up to `need` (explicit distances;
    /// the first start among equals).
    fn fill_best(&mut self, need: usize) {
        let upto = need.saturating_add(1).min(NUM_LEN_CODES);
        let best = self.best_a.get_mut(..upto).unwrap_or(&mut []);
        best.fill((f64::INFINITY, 0));
        for (t, p) in self.prep.iter().enumerate() {
            // `explicit_at` without a bounds check per code: the same sums,
            // infinite past the end of the row.
            for (slot, &c) in best.iter_mut().zip(p.explicit.iter().chain(infinite())) {
                keep_first_min(slot, (p.base + c, t));
            }
        }
    }

    /// Copy code and distance context of copy length `len`.
    #[inline]
    fn len_code(&self, len: u32) -> (usize, usize) {
        match self
            .len_codes
            .get(usize::try_from(len).unwrap_or(usize::MAX))
        {
            Some(&(cc, ctx)) => (usize::from(cc), usize::from(ctx)),
            None => (copy_code(len), distance_context(len)),
        }
    }

    fn arrival_from(st: &Start, cost: f64, push: Option<u32>) -> Arrival {
        Arrival {
            cost,
            pred: st.label,
            pred_shortcut: st.shortcut,
            dist: 0,
            len: 0,
            kind: 0,
            word_len: 0,
            cache: push.map_or(st.cache, |d| pushed(st.cache, d)),
        }
    }

    /// Explicit distances from the match table: for each length, the cheapest
    /// distance among the frontier entries that reach it.
    fn explicit(&self, g: &mut Graph, starts: &[Start]) {
        let Some(&(max_len, _)) = self.front.last() else {
            return;
        };
        let mut e = 0usize;
        self.each_len(max_len, |len| {
            while self.front.get(e).is_some_and(|f| f.0 < len) {
                e = e.saturating_add(1);
            }
            let (cc, ctx) = self.len_code(len);
            let Some(&(dcost, entry)) = self.suffix.get(e).and_then(|x| x.get(ctx)) else {
                return;
            };
            let (a, t) = self.best_a.get(cc).copied().unwrap_or_default();
            let (Some(st), Some(&(_, dist))) = (starts.get(t), self.front.get(entry)) else {
                return;
            };
            let mut arr = Self::arrival_from(st, a + dcost, Some(dist));
            arr.dist = dist;
            arr.len = len;
            arr.kind = KIND_EXPLICIT;
            g.relax(
                self.s.saturating_add(usize::try_from(len).unwrap_or(0)),
                &arr,
            );
        });
    }

    /// Loads the frontier at the current position and its per-context suffix
    /// minimum distance costs.
    fn load_frontier(&mut self) {
        self.front.clear();
        for m in self.seg.frontiers.get(self.abs) {
            if m.dist > self.max_dist {
                break;
            }
            let len = m.len.min(self.avail);
            if len >= 2 {
                self.front.push((len, m.dist));
            }
        }
        self.suffix.clear();
        self.suffix
            .resize(self.front.len(), [(f64::INFINITY, 0); 4]);
        let model = self.inp.model;
        let trees: [usize; 4] = core::array::from_fn(|c| model.dist_tree(self.dist_type, c));
        let mut acc = [(f64::INFINITY, 0usize); 4];
        for (e, &(_, dist)) in self.front.iter().enumerate().rev() {
            let costs = model.explicit_distances(trees, dist);
            for (slot, &cost) in acc.iter_mut().zip(&costs) {
                keep_min(slot, (cost, e));
            }
            if let Some(x) = self.suffix.get_mut(e) {
                *x = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests;
