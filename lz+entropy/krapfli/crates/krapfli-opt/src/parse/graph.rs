// SPDX-License-Identifier: MIT
//! The parse graph: up to `M` labels per output position, each the cheapest
//! known arrival with a distinct distance cache, plus the start queue.

use super::codes::cache_hash;
use crate::checked;
use crate::types::Error;

/// Marker for "no label".
pub(super) const NONE: u32 = u32::MAX;
/// Index of the root label: where the first command of a segment starts.
pub(super) const ROOT: u32 = u32::MAX - 1;
/// Kind of an explicit (prefix-coded) backward distance.
pub(super) const KIND_EXPLICIT: u8 = 16;
/// Kind of an implicit last distance (command symbol below 128).
pub(super) const KIND_IMPLICIT: u8 = 17;
/// Kind of a static dictionary reference.
pub(super) const KIND_DICT: u8 = 18;

/// True when a command of this kind pushes its distance onto the cache.
pub(super) const fn pushes(kind: u8) -> bool {
    matches!(kind, 1..=KIND_EXPLICIT)
}

/// The cheapest known command ending at a position, for one cache state.
#[derive(Debug, Clone, Copy)]
pub(super) struct Label {
    /// Total cost of the parse up to this position.
    pub(super) cost: f64,
    /// Label where the command's insert starts.
    pub(super) pred: u32,
    /// Nearest label at or before this one whose command pushed a distance.
    pub(super) shortcut: u32,
    /// Distance as coded in the stream.
    pub(super) dist: u32,
    /// Output bytes produced by the copy.
    pub(super) len: u32,
    /// Hash of the distance cache after the command.
    pub(super) hash: u32,
    /// Short code 0..=15, or one of the `KIND_` constants.
    pub(super) kind: u8,
    /// Dictionary word length (dictionary references only).
    pub(super) word_len: u8,
}

const EMPTY: Label = Label {
    cost: f64::INFINITY,
    pred: NONE,
    shortcut: NONE,
    dist: 0,
    len: 0,
    hash: 0,
    kind: 0,
    word_len: 0,
};

/// A proposed arrival at a position.
#[derive(Debug, Clone, Copy)]
pub(super) struct Arrival {
    pub(super) cost: f64,
    pub(super) pred: u32,
    pub(super) pred_shortcut: u32,
    pub(super) dist: u32,
    pub(super) len: u32,
    pub(super) kind: u8,
    pub(super) word_len: u8,
    /// Distance cache after the command.
    pub(super) cache: [u32; 4],
}

/// Labels of the positions `lo..=hi` of one segment, plus the root label (the
/// start of the segment's first command, at or before `lo`).
pub(super) struct Graph {
    labels: Vec<Label>,
    /// Highest label cost of every position: the cost an arrival must beat.
    worst: Vec<f64>,
    m: usize,
    lo: usize,
    root: Label,
    root_node: usize,
    start_cache: [u32; 4],
}

impl Graph {
    /// A graph over positions `lo..=hi` with `m` labels per position and its
    /// root at `root_node <= lo` with distance cache `start_cache`.
    pub(super) fn new(
        (root_node, lo, hi): (usize, usize, usize),
        m: usize,
        start_cache: [u32; 4],
    ) -> Result<Self, Error> {
        let m = m.max(1);
        let count = hi
            .checked_sub(lo)
            .and_then(|x| x.checked_add(1))
            .and_then(|x| x.checked_mul(m))
            .ok_or(Error::AllocationFailed)?;
        if u32::try_from(count).map_or(true, |c| c >= ROOT) || root_node > lo {
            return Err(Error::AllocationFailed);
        }
        let mut labels = Vec::new();
        labels
            .try_reserve_exact(count)
            .map_err(|_| Error::AllocationFailed)?;
        labels.resize(count, EMPTY);
        let nodes = count.checked_div(m).unwrap_or(0);
        let mut worst = Vec::new();
        worst
            .try_reserve_exact(nodes)
            .map_err(|_| Error::AllocationFailed)?;
        worst.resize(nodes, f64::INFINITY);
        let root = Label {
            cost: 0.0,
            hash: cache_hash(start_cache),
            ..EMPTY
        };
        Ok(Self {
            labels,
            worst,
            m,
            lo,
            root,
            root_node,
            start_cache,
        })
    }

    /// Index of label `slot` of position `node`.
    pub(super) fn index(&self, node: usize, slot: usize) -> usize {
        node.saturating_sub(self.lo)
            .saturating_mul(self.m)
            .saturating_add(slot)
    }

    /// Position of a label index.
    pub(super) fn node_of(&self, label: u32) -> usize {
        if label == ROOT {
            return self.root_node;
        }
        usize::try_from(label)
            .unwrap_or(usize::MAX)
            .checked_div(self.m)
            .unwrap_or(0)
            .saturating_add(self.lo)
    }

    /// The label at `index`.
    pub(super) fn get(&self, index: u32) -> Option<&Label> {
        if index == ROOT {
            return Some(&self.root);
        }
        self.labels.get(usize::try_from(index).ok()?)
    }

    /// The labels of position `node` (none before the first position).
    pub(super) fn at(&self, node: usize) -> &[Label] {
        if node < self.lo {
            return &[];
        }
        let lo = self.index(node, 0);
        self.labels
            .get(lo..lo.saturating_add(self.m))
            .unwrap_or(&[])
    }

    /// The distance cache after the command of `label`.
    pub(super) fn cache_of(&self, label: u32) -> [u32; 4] {
        let mut pushed = [0u32; 4];
        let mut count = 0usize;
        let mut x = self.get(label).map_or(NONE, |l| l.shortcut);
        while let Some(lab) = self.get(x) {
            let Some(slot) = pushed.get_mut(count) else {
                break;
            };
            *slot = lab.dist;
            count = count.saturating_add(1);
            x = self.get(lab.pred).map_or(NONE, |p| p.shortcut);
        }
        let from_start = self.start_cache.iter();
        let mut out = pushed;
        for (o, v) in out.iter_mut().skip(count).zip(from_start) {
            *o = *v;
        }
        out
    }

    /// The cost an arrival at `node` must beat to be recorded.
    #[inline]
    pub(super) fn threshold(&self, node: usize) -> f64 {
        node.checked_sub(self.lo)
            .and_then(|k| self.worst.get(k))
            .copied()
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Records `a` at position `node` if it is among the `m` best distinct caches.
    #[inline]
    pub(super) fn relax(&mut self, node: usize, a: &Arrival) {
        let Some(k) = node.checked_sub(self.lo) else {
            return;
        };
        match self.worst.get(k) {
            Some(&w) if a.cost < w => self.relax_slow(k, a),
            _ => {}
        }
    }

    /// [`Self::relax`] once the arrival beats the worst label of position
    /// `lo + k`.
    fn relax_slow(&mut self, k: usize, a: &Arrival) {
        let lo = k.saturating_mul(self.m);
        let m = self.m;
        let Some(slots) = self.labels.get_mut(lo..lo.saturating_add(m)) else {
            return;
        };
        let (slot, hash) = if m == 1 {
            (0, 0)
        } else {
            match choose_slot(slots, a) {
                Some(x) => x,
                None => return,
            }
        };
        let index = u32::try_from(lo.saturating_add(slot)).unwrap_or(NONE);
        if let Some(l) = slots.get_mut(slot) {
            *l = Label {
                cost: a.cost,
                pred: a.pred,
                shortcut: if pushes(a.kind) {
                    index
                } else {
                    a.pred_shortcut
                },
                dist: a.dist,
                len: a.len,
                hash,
                kind: a.kind,
                word_len: a.word_len,
            };
        }
        let worst = slots
            .iter()
            .map(|l| l.cost)
            .fold(f64::NEG_INFINITY, f64::max);
        if let Some(w) = self.worst.get_mut(k) {
            *w = worst;
        }
    }
}

/// The slot an arrival replaces among labels with distinct caches, with its hash.
fn choose_slot(slots: &[Label], a: &Arrival) -> Option<(usize, u32)> {
    let mut worst = 0usize;
    let mut worst_cost = f64::NEG_INFINITY;
    for (i, l) in slots.iter().enumerate() {
        if l.cost > worst_cost {
            worst_cost = l.cost;
            worst = i;
        }
    }
    if a.cost >= worst_cost {
        return None;
    }
    let hash = cache_hash(a.cache);
    for (i, l) in slots.iter().enumerate() {
        if l.cost.is_finite() && l.hash == hash {
            return (a.cost < l.cost).then_some((i, hash));
        }
    }
    Some((worst, hash))
}

/// A candidate command start: a label and what the parser needs from it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Start {
    pub(super) cost: f64,
    /// Cost minus the literal cost of the prefix (the queue order).
    pub(super) costdiff: f64,
    pub(super) label: u32,
    pub(super) shortcut: u32,
    pub(super) node: usize,
    pub(super) cache: [u32; 4],
    pub(super) cmd_type: u8,
}

/// The `k` best starts seen so far, ordered by `costdiff`.
pub(super) struct StartQueue {
    entries: Vec<Start>,
    k: usize,
}

impl StartQueue {
    pub(super) fn new(k: usize) -> Result<Self, Error> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(k.saturating_add(1))
            .map_err(|_| Error::AllocationFailed)?;
        Ok(Self {
            entries,
            k: k.max(1),
        })
    }

    pub(super) fn entries(&self) -> &[Start] {
        &self.entries
    }

    pub(super) fn push(&mut self, s: Start) -> Result<(), Error> {
        let at = self.entries.partition_point(|e| e.costdiff <= s.costdiff);
        if at >= self.k {
            return Ok(());
        }
        checked::insert(&mut self.entries, at, s)?;
        self.entries.truncate(self.k);
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn arrival(cost: f64, pred: u32, kind: u8, dist: u32, cache: [u32; 4]) -> Arrival {
        Arrival {
            cost,
            pred,
            pred_shortcut: NONE,
            dist,
            len: 2,
            kind,
            word_len: 0,
            cache,
        }
    }

    #[test]
    fn cache_walk_and_labels() {
        let start = [4, 11, 15, 16];
        let mut g = Graph::new((0, 0, 10), 2, start).unwrap();
        g.relax(2, &arrival(5.0, ROOT, KIND_EXPLICIT, 7, [7, 4, 11, 15]));
        let l2 = u32::try_from(g.index(2, 0)).unwrap();
        assert_eq!(g.cache_of(l2), [7, 4, 11, 15]);
        let mut a = arrival(9.0, l2, 0, 7, [7, 4, 11, 15]);
        a.pred_shortcut = g.get(l2).unwrap().shortcut;
        g.relax(4, &a);
        let l4 = u32::try_from(g.index(4, 0)).unwrap();
        assert_eq!(g.cache_of(l4), [7, 4, 11, 15]);
        // A second label with another cache is kept; a costlier duplicate is not.
        g.relax(4, &arrival(10.0, ROOT, KIND_EXPLICIT, 3, [3, 4, 11, 15]));
        g.relax(4, &arrival(11.0, ROOT, KIND_EXPLICIT, 3, [3, 4, 11, 15]));
        let costs: Vec<f64> = g.at(4).iter().map(|l| l.cost).collect();
        assert_eq!(costs, vec![9.0, 10.0]);
        assert_eq!(g.cache_of(ROOT), start);
        assert_eq!(g.node_of(l4), 4);
    }

    #[test]
    fn segment_offsets() {
        let start = [1, 2, 3, 4];
        let mut g = Graph::new((5, 8, 12), 1, start).unwrap();
        assert_eq!(g.node_of(ROOT), 5);
        assert_eq!(g.get(ROOT).map(|l| l.cost), Some(0.0));
        assert!(g.at(7).is_empty());
        assert_eq!(g.at(12).len(), 1);
        assert!(g.at(13).is_empty());
        g.relax(10, &arrival(3.0, ROOT, KIND_EXPLICIT, 9, [9, 1, 2, 3]));
        g.relax(7, &arrival(1.0, ROOT, KIND_EXPLICIT, 9, [9, 1, 2, 3]));
        let l = u32::try_from(g.index(10, 0)).unwrap();
        assert_eq!(g.node_of(l), 10);
        assert_eq!(g.cache_of(l), [9, 1, 2, 3]);
        assert_eq!(g.threshold(10), 3.0);
        assert!(Graph::new((9, 8, 12), 1, start).is_err());
    }

    #[test]
    fn queue_keeps_best() {
        let mut q = StartQueue::new(2).unwrap();
        for (i, c) in [3.0, 1.0, 2.0, 0.5].iter().enumerate() {
            q.push(Start {
                cost: *c,
                costdiff: *c,
                label: u32::try_from(i).unwrap(),
                shortcut: NONE,
                node: i,
                cache: [0; 4],
                cmd_type: 0,
            })
            .unwrap();
        }
        let got: Vec<f64> = q.entries().iter().map(|s| s.costdiff).collect();
        assert_eq!(got, vec![0.5, 1.0]);
    }

    #[test]
    fn only_positions_before_the_first_have_no_labels() {
        let mut g = Graph::new((0, 3, 6), 1, [4, 11, 15, 16]).unwrap();
        assert_eq!(g.at(2).len(), 0);
        g.relax(3, &arrival(5.0, ROOT, 0, 1, [1, 2, 3, 4]));
        assert_eq!(g.at(3).len(), 1);
        assert_eq!(g.at(3).first().map(|l| l.cost), Some(5.0));
    }
}
