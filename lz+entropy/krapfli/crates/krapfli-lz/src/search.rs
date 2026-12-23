// SPDX-License-Identifier: MIT
//! Simultaneous search and insert in the binary search tree (LZMA `bt` style).
//!
//! # The structure
//!
//! Per two-byte bucket, the tree is a treap over positions: a binary search tree by
//! the *key* of a position (its suffix truncated to `K = min(nice_len, max_len)`
//! bytes, or to the end of the data), and a heap by recency (every parent is more
//! recent than its children). Inserting position `i` makes it the new bucket root and
//! splits the old tree along the search path into its left (smaller keys) and right
//! (larger keys) subtrees. A node whose key equals the new key is unlinked and
//! replaced, because the newer position dominates it for every later query.
//!
//! # Why the path holds the whole frontier
//!
//! For a length `L <= K`, the positions whose key shares `L` bytes with `i`'s key form
//! a contiguous key range around `i`'s insertion point. In a treap the most recent node
//! of a contiguous key range is the lowest common ancestor of the range, and it lies on
//! the search path of every key that sorts inside the range. So the walk visits, for
//! every `L`, the nearest position matching at least `L` bytes, and the visited nodes
//! are reached in strictly increasing distance (heap order). Picking every visited
//! node that beats the best length so far gives the frontier.
//!
//! # Cost control
//!
//! A comparison starts at a proven lower bound on the common prefix: the larger of
//! the classic `min(len_less, len_greater)` bound and a *seed* carried from the
//! previous position (if node `p - 1` matched `l` bytes at position `i - 1`, node `p`
//! matches at least `l - 1` bytes at `i`). The seed makes long repeats and runs
//! (all zeros, periodic data) cost O(1) per position for nodes that were also on the
//! previous path.

use crate::compare::common_prefix_from;
use crate::tree::{EMPTY, Tree, bucket_key};
use crate::{Config, Error};

/// One visited node: its distance from the current position and the verified length
/// of the common prefix (the true match length for the node that ends the search).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Visit {
    /// Backward distance, `>= 1`.
    pub(crate) dist: u32,
    /// Verified common-prefix length; a lower bound of the true match length, equal
    /// to it except where the comparison cap was reached.
    pub(crate) len: u32,
}

/// Per-position limits derived from the config and the remaining input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Key length `K = min(nice_len, max_len)`.
    key_len: usize,
    /// Tree comparison cap: `min(K, n - i)`.
    cmp_cap: usize,
    /// Reported length cap: `min(max_len, n - i)`. Invariant: `cmp_cap <= true_cap`.
    true_cap: usize,
    /// Window size.
    max_distance: usize,
    /// Node budget, `None` for unlimited.
    depth: Option<u32>,
}

/// Widens a `u32` to `usize`, saturating on (hypothetical) 16-bit targets.
fn widen(x: u32) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

impl Limits {
    /// Limits for position `i` of an input of length `n`.
    pub(crate) fn at(config: &Config, n: usize, i: usize) -> Self {
        let avail = n.saturating_sub(i);
        let key_len = widen(config.key_len());
        Self {
            key_len,
            cmp_cap: key_len.min(avail),
            true_cap: widen(config.max_len).min(avail),
            max_distance: config.max_distance,
            depth: config.depth,
        }
    }
}

/// Mutable state of one walk down the tree.
struct Walk {
    /// Link index that receives the next node found smaller than the new key.
    less: usize,
    /// Link index that receives the next node found larger than the new key.
    greater: usize,
    /// Common prefix of the new key with the largest node linked on the `less` side.
    len_less: usize,
    /// Common prefix of the new key with the smallest node linked on the `greater` side.
    len_greater: usize,
    /// Remaining node budget.
    budget: Option<u32>,
    /// Cursor into the previous path for seed lookups (distances only grow).
    seed_idx: usize,
}

impl Walk {
    /// Consumes one unit of budget; false when the budget is exhausted.
    fn take_budget(&mut self) -> bool {
        match self.budget {
            None => true,
            Some(0) => false,
            Some(b) => {
                self.budget = Some(b.saturating_sub(1));
                true
            }
        }
    }
}

/// The position being inserted.
#[derive(Clone, Copy)]
struct Query<'d> {
    data: &'d [u8],
    i: usize,
    /// [`Tree::slot`] of `i`.
    slot: usize,
    lim: &'d Limits,
}

/// A visited node that did not match the full key.
#[derive(Clone, Copy)]
struct Node {
    /// Its position.
    cur: u32,
    /// Index of its left-child link.
    pair: usize,
    /// Its common prefix with the new key.
    len: usize,
    /// True when its key is smaller than the new key.
    less: bool,
}

/// Outcome of one walk step.
enum Step {
    /// Continue at this position (or [`EMPTY`]).
    Next(u32),
    /// The walk is finished and the new node is fully linked.
    Stop,
}

/// Distance from `i` to node `cur`, if `cur` is a real node inside the window.
///
/// Invariant: a returned distance `d` satisfies `1 <= d <= min(i, max_distance)`.
fn window_distance(i: usize, cur: u32, max_distance: usize) -> Option<usize> {
    if cur == EMPTY {
        return None;
    }
    let dist = i.checked_sub(widen(cur))?;
    (dist >= 1 && dist <= max_distance).then_some(dist)
}

/// Lower bound on the match length at distance `dist` from the previous path.
///
/// `prev` is the previous position's path (strictly increasing distances) and `idx`
/// a cursor that only moves forward; lookups must come with non-decreasing `dist`.
/// Returns `l - 1` if `prev` holds `(dist, l)`, else 0. Sound because a match of `l`
/// bytes at `(i - 1, dist)` implies one of `l - 1` bytes at `(i, dist)`.
fn seed_for(prev: &[Visit], idx: &mut usize, dist: u32) -> usize {
    while let Some(v) = prev.get(*idx) {
        if v.dist >= dist {
            return if v.dist == dist {
                widen(v.len).saturating_sub(1)
            } else {
                0
            };
        }
        *idx = idx.saturating_add(1);
    }
    0
}

/// The search index: the tree plus the current and previous search paths.
pub(crate) struct Index {
    tree: Tree,
    /// Nodes visited for the most recent position, in walk order.
    path: Vec<Visit>,
    /// Nodes visited for the position before it (only if that was `last_pos - 1`).
    prev: Vec<Visit>,
    /// Most recent position searched.
    last_pos: Option<usize>,
}

impl Index {
    /// Creates an empty index for `n` bytes and the given window.
    ///
    /// # Errors
    ///
    /// Propagates allocation failures.
    pub(crate) fn new(n: usize, max_distance: usize) -> Result<Self, Error> {
        Ok(Self {
            tree: Tree::new(n, max_distance)?,
            path: Vec::new(),
            prev: Vec::new(),
            last_pos: None,
        })
    }

    /// Nodes visited by the most recent [`Index::insert`], in strictly increasing distance.
    pub(crate) fn path(&self) -> &[Visit] {
        &self.path
    }

    /// Bytes of heap memory held.
    pub(crate) fn heap_bytes(&self) -> usize {
        let visits = self.path.capacity().saturating_add(self.prev.capacity());
        self.tree
            .heap_bytes()
            .saturating_add(visits.saturating_mul(core::mem::size_of::<Visit>()))
    }

    /// Inserts position `i` and records every visited node in the path.
    ///
    /// Precondition: positions are inserted in increasing order, each exactly once.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationFailed`], or [`Error::InvariantViolated`] on an internal bug.
    pub(crate) fn insert(&mut self, data: &[u8], i: usize, lim: &Limits) -> Result<(), Error> {
        self.rotate_paths(i);
        let Some(key) = bucket_key(data, i) else {
            return Ok(());
        };
        let new_slot = self.tree.slot(i)?;
        let pos = u32::try_from(i).map_err(|_| Error::InputTooLarge)?;
        let mut cur = self.tree.replace_root(key, pos)?;
        let mut walk = Walk {
            less: new_slot,
            greater: new_slot.checked_add(1).ok_or(Error::InvariantViolated)?,
            len_less: 0,
            len_greater: 0,
            budget: lim.depth,
            seed_idx: 0,
        };
        let query = Query {
            data,
            i,
            slot: new_slot,
            lim,
        };
        loop {
            match self.step(&query, cur, &mut walk)? {
                Step::Next(next) => cur = next,
                Step::Stop => return Ok(()),
            }
        }
    }

    /// Moves the current path to `prev` (or drops it if `i` does not follow it).
    fn rotate_paths(&mut self, i: usize) {
        core::mem::swap(&mut self.path, &mut self.prev);
        self.path.clear();
        if self.last_pos.and_then(|p| p.checked_add(1)) != Some(i) {
            self.prev.clear();
        }
        self.last_pos = Some(i);
    }

    /// Visits node `cur` (or ends the walk if it is absent, out of window, or over budget).
    fn step(&mut self, query: &Query<'_>, cur: u32, walk: &mut Walk) -> Result<Step, Error> {
        let Query { data, i, lim, .. } = *query;
        let Some(dist) = window_distance(i, cur, lim.max_distance) else {
            return self.close(walk);
        };
        if !walk.take_budget() {
            return self.close(walk);
        }
        let p = i.checked_sub(dist).ok_or(Error::InvariantViolated)?;
        let pair = self.tree.slot_back(query.slot, dist, p)?;
        let dist32 = u32::try_from(dist).map_err(|_| Error::InvariantViolated)?;
        let seed = seed_for(&self.prev, &mut walk.seed_idx, dist32);
        let start = walk.len_less.min(walk.len_greater).max(seed);
        let len = common_prefix_from(data, p, i, start, lim.cmp_cap);
        if len >= lim.key_len {
            let full = if lim.key_len < lim.true_cap {
                common_prefix_from(data, p, i, len.max(seed), lim.true_cap)
            } else {
                len
            };
            self.record(dist32, full)?;
            return self.replace(walk, pair);
        }
        self.record(dist32, len)?;
        let less = len < lim.cmp_cap && byte(data, p, len)? < byte(data, i, len)?;
        self.descend(
            walk,
            Node {
                cur,
                pair,
                len,
                less,
            },
        )
    }

    /// Appends a visit to the path.
    fn record(&mut self, dist: u32, len: usize) -> Result<(), Error> {
        let len = u32::try_from(len).map_err(|_| Error::InvariantViolated)?;
        self.path
            .try_reserve(1)
            .map_err(|_| Error::AllocationFailed)?;
        self.path.push(Visit { dist, len });
        Ok(())
    }

    /// Links `node` on its side of the split and returns the child to continue with.
    ///
    /// When the new key is exhausted (`len == n - i < K`), the new key is a proper
    /// prefix of the node's key, so the node is larger (`node.less == false`).
    fn descend(&mut self, walk: &mut Walk, node: Node) -> Result<Step, Error> {
        let right = node.pair.checked_add(1).ok_or(Error::InvariantViolated)?;
        if node.less {
            self.tree.set_link(walk.less, node.cur)?;
            walk.less = right;
            walk.len_less = node.len;
            Ok(Step::Next(self.tree.link(right)?))
        } else {
            self.tree.set_link(walk.greater, node.cur)?;
            walk.greater = node.pair;
            walk.len_greater = node.len;
            Ok(Step::Next(self.tree.link(node.pair)?))
        }
    }

    /// Unlinks the node in `pair` (equal key) by handing its children to the new node.
    fn replace(&mut self, walk: &Walk, pair: usize) -> Result<Step, Error> {
        let right = pair.checked_add(1).ok_or(Error::InvariantViolated)?;
        let left_child = self.tree.link(pair)?;
        let right_child = self.tree.link(right)?;
        self.tree.set_link(walk.less, left_child)?;
        self.tree.set_link(walk.greater, right_child)?;
        Ok(Step::Stop)
    }

    /// Terminates both open sides of the new node.
    fn close(&mut self, walk: &Walk) -> Result<Step, Error> {
        self.tree.set_link(walk.less, EMPTY)?;
        self.tree.set_link(walk.greater, EMPTY)?;
        Ok(Step::Stop)
    }
}

/// `data[base + off]`, or [`Error::InvariantViolated`] if out of range.
fn byte(data: &[u8], base: usize, off: usize) -> Result<u8, Error> {
    base.checked_add(off)
        .and_then(|k| data.get(k))
        .copied()
        .ok_or(Error::InvariantViolated)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    #[test]
    fn window_distance_rules() {
        assert_eq!(window_distance(10, EMPTY, 100), None);
        assert_eq!(window_distance(10, 10, 100), None);
        assert_eq!(window_distance(10, 11, 100), None);
        assert_eq!(window_distance(10, 4, 5), None);
        assert_eq!(window_distance(10, 5, 5), Some(5));
    }

    #[test]
    fn seeds_follow_previous_path() {
        let prev = [
            Visit { dist: 2, len: 5 },
            Visit { dist: 7, len: 1 },
            Visit { dist: 9, len: 0 },
        ];
        let mut idx = 0;
        assert_eq!(seed_for(&prev, &mut idx, 1), 0);
        assert_eq!(seed_for(&prev, &mut idx, 2), 4);
        assert_eq!(seed_for(&prev, &mut idx, 5), 0);
        assert_eq!(seed_for(&prev, &mut idx, 7), 0);
        assert_eq!(seed_for(&prev, &mut idx, 9), 0);
        assert_eq!(seed_for(&prev, &mut idx, 10), 0);
        assert_eq!(idx, 3);
    }

    #[test]
    fn budget_counts_down() {
        let mut w = Walk {
            less: 0,
            greater: 1,
            len_less: 0,
            len_greater: 0,
            budget: Some(2),
            seed_idx: 0,
        };
        assert!(w.take_budget());
        assert!(w.take_budget());
        assert!(!w.take_budget());
        w.budget = None;
        assert!(w.take_budget());
    }

    #[test]
    fn byte_bounds() {
        assert_eq!(byte(b"abc", 1, 1), Ok(b'c'));
        assert_eq!(byte(b"abc", 2, 1), Err(Error::InvariantViolated));
        assert_eq!(byte(b"abc", usize::MAX, 1), Err(Error::InvariantViolated));
    }

    #[test]
    fn heap_bytes_counts_tree_and_paths() {
        let data = b"abababababab";
        let cfg = Config::exact();
        let mut idx = Index::new(data.len(), cfg.max_distance).unwrap();
        let empty = idx.heap_bytes();
        assert_eq!(empty, idx.tree.heap_bytes());
        assert!(empty >= 4 * 65_536);
        for i in 0..data.len() {
            let lim = Limits::at(&cfg, data.len(), i);
            idx.insert(data, i, &lim).unwrap();
        }
        let visits = idx.path.capacity() + idx.prev.capacity();
        assert!(visits > 0);
        assert_eq!(
            idx.heap_bytes(),
            idx.tree.heap_bytes() + visits * core::mem::size_of::<Visit>()
        );
        assert!(idx.heap_bytes() > empty);
    }
}
