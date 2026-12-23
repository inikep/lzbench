// SPDX-License-Identifier: MIT
//! Memos of pure computations, keyed by their full inputs, so a hit
//! returns exactly what the computation would.
//!
//! - Exact tree costs (per thread): the near-exact layout cost rebuilds the
//!   optimal code of every tree, yet most trees are unchanged between
//!   consecutive evaluations.
//! - Re-clustered layouts (shared by the jobs of one category search):
//!   candidates with different switch costs often reach the same layout.

use super::engine::Layout;
use crate::types::Error;
use core::hash::{BuildHasherDefault, Hasher};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Condvar, Mutex};

/// Entries kept per thread before the memo is cleared.
const CAPACITY: usize = 1 << 12;

/// A fast non-cryptographic hasher (multiply and rotate per 8-byte word).
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct WordHasher(u64);

impl WordHasher {
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

impl Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        for &b in rest {
            self.mix(u64::from(b));
        }
    }

    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    fn write_usize(&mut self, i: usize) {
        self.mix(u64::try_from(i).unwrap_or(u64::MAX));
    }
}

type Map = HashMap<Box<[u32]>, u64, BuildHasherDefault<WordHasher>>;

thread_local! {
    static TREES: RefCell<Map> = RefCell::new(Map::default());
}

/// `compute(hist)`, memoized per thread by the content of `hist`.
///
/// # Errors
/// Whatever `compute` returns (errors are not memoized).
pub(super) fn tree_cost<E>(
    hist: &[u32],
    compute: impl FnOnce(&[u32]) -> Result<u64, E>,
) -> Result<u64, E> {
    // A cache that is busy (never the case in practice) just misses.
    if let Some(v) = TREES.with(|m| m.try_borrow().ok().and_then(|m| m.get(hist).copied())) {
        return Ok(v);
    }
    let v = compute(hist)?;
    TREES.with(|m| {
        // A cache that is busy (never the case in practice) just skips the store.
        if let Ok(mut m) = m.try_borrow_mut() {
            if m.len() >= CAPACITY {
                m.clear();
            }
            m.insert(hist.into(), v);
        }
    });
    Ok(v)
}

/// Most bytes of layouts a [`LayoutMemo`] keeps.
const LAYOUT_BYTES: usize = 64 << 20;

/// Inputs of one re-clustering besides the (fixed) source.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ReclusterKey {
    /// The layout re-clustered.
    pub(super) layout: Layout,
    /// From scratch or incremental.
    pub(super) scratch: bool,
    /// The configuration fields re-clustering reads.
    pub(super) params: [usize; 5],
}

fn layout_bytes(l: &Layout) -> usize {
    l.types
        .len()
        .saturating_add(l.map.len())
        .saturating_add(l.modes.len())
}

/// A memo entry: being computed by some thread, or done.
#[derive(Debug)]
enum Slot {
    Pending,
    Done(Layout),
}

type Table = HashMap<ReclusterKey, Slot, BuildHasherDefault<WordHasher>>;

/// Re-clustering results of one source, shared between threads. A thread
/// asking for a result another thread is computing waits for it.
#[derive(Debug, Default)]
pub(super) struct LayoutMemo {
    inner: Mutex<(Table, usize)>,
    ready: Condvar,
}

/// Removes a pending entry (and wakes waiters) unless completed.
struct PendingGuard<'m> {
    memo: &'m LayoutMemo,
    key: Option<ReclusterKey>,
}

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take()
            && let Ok(mut guard) = self.memo.inner.lock()
        {
            guard.0.remove(&key);
            self.memo.ready.notify_all();
        }
    }
}

impl LayoutMemo {
    /// `compute()`, memoized by `key`.
    ///
    /// # Errors
    /// Whatever `compute` returns (errors are not memoized).
    pub(super) fn recluster(
        &self,
        key: ReclusterKey,
        compute: impl FnOnce() -> Result<Layout, Error>,
    ) -> Result<Layout, Error> {
        let Ok(mut guard) = self.inner.lock() else {
            return compute();
        };
        loop {
            match guard.0.get(&key) {
                Some(Slot::Done(hit)) => return Ok(hit.clone()),
                Some(Slot::Pending) => match self.ready.wait(guard) {
                    Ok(g) => guard = g,
                    Err(_) => return compute(),
                },
                None => break,
            }
        }
        guard.0.insert(key.clone(), Slot::Pending);
        drop(guard);
        let mut pending = PendingGuard {
            memo: self,
            key: Some(key),
        };
        let out = compute()?;
        if let (Ok(mut guard), Some(key)) = (self.inner.lock(), pending.key.take()) {
            let size = layout_bytes(&key.layout).saturating_add(layout_bytes(&out));
            if guard.1.saturating_add(size) <= LAYOUT_BYTES {
                guard.1 = guard.1.saturating_add(size);
                guard.0.insert(key, Slot::Done(out.clone()));
            } else {
                guard.0.remove(&key);
            }
            self.ready.notify_all();
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
mod tests {
    use super::*;

    #[test]
    fn memoizes() {
        let calls = core::cell::Cell::new(0u32);
        let f = |h: &[u32]| -> Result<u64, ()> {
            calls.set(calls.get().saturating_add(1));
            Ok(h.iter().map(|&x| u64::from(x)).sum())
        };
        assert_eq!(tree_cost(&[1, 2, 3], f), Ok(6));
        assert_eq!(tree_cost(&[1, 2, 3], f), Ok(6));
        assert_eq!(tree_cost(&[1, 2, 4], f), Ok(7));
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn tree_cost_errors_are_not_memoized() {
        assert_eq!(
            tree_cost(&[9, 9, 9, 9], |_| Err::<u64, _>("boom")),
            Err("boom")
        );
        assert_eq!(tree_cost(&[9, 9, 9, 9], |_| Ok::<_, &str>(5)), Ok(5));
        assert_eq!(tree_cost(&[9, 9, 9, 9], |_| Err::<u64, _>("again")), Ok(5));
    }

    fn hashed(f: impl Fn(&mut WordHasher)) -> u64 {
        let mut h = WordHasher::default();
        f(&mut h);
        h.finish()
    }

    #[test]
    fn hasher_depends_on_every_written_value() {
        assert_ne!(hashed(|h| h.write_u32(1)), hashed(|h| h.write_u32(2)));
        assert_ne!(hashed(|h| h.write_u64(1)), hashed(|h| h.write_u64(2)));
        assert_ne!(hashed(|h| h.write_usize(1)), hashed(|h| h.write_usize(2)));
        assert_ne!(hashed(|h| h.write_u32(0)), hashed(|h| h.write_u32(1)));
        // Equal values hash equally regardless of the width used to write them.
        assert_eq!(hashed(|h| h.write_u32(7)), hashed(|h| h.write_u64(7)));
        assert_eq!(hashed(|h| h.write_usize(7)), hashed(|h| h.write_u64(7)));
        // Whole words and trailing bytes both count.
        assert_ne!(hashed(|h| h.write(&[1; 9])), hashed(|h| h.write(&[1; 8])));
        assert_ne!(
            hashed(|h| h.write(&[1; 9])),
            hashed(|h| h.write(&[1, 1, 1, 1, 1, 1, 1, 1, 2]))
        );
        // Order matters.
        assert_ne!(
            hashed(|h| {
                h.write_u64(1);
                h.write_u64(2);
            }),
            hashed(|h| {
                h.write_u64(2);
                h.write_u64(1);
            })
        );
    }

    #[test]
    fn every_bit_of_a_value_counts() {
        // After writing 1 the state is the multiplier; a value equal to that
        // state rotated as `mix` rotates it cancels out under XOR, which OR
        // would not tell from 0.
        let state = 0x517C_C1B7_2722_0A95u64.rotate_left(5);
        let then = |v: u64| {
            hashed(|h| {
                h.write_u64(1);
                h.write_u64(v);
            })
        };
        assert_ne!(then(state), then(0));
        assert_eq!(then(state), 0);
    }

    #[test]
    fn the_tree_memo_keeps_up_to_its_capacity() {
        let len = || TREES.with(|m| m.borrow().len());
        TREES.with(|m| m.borrow_mut().clear());
        for i in 0..10u32 {
            assert_eq!(tree_cost(&[i, 0xFEED], |_| Ok::<_, ()>(1)), Ok(1));
        }
        assert_eq!(len(), 10);
        for i in 10..u32::try_from(CAPACITY).unwrap() {
            assert_eq!(tree_cost(&[i, 0xFEED], |_| Ok::<_, ()>(1)), Ok(1));
        }
        assert_eq!(len(), CAPACITY);
        // The next new entry clears the memo first.
        assert_eq!(tree_cost(&[0xBEEF, 0xFEED], |_| Ok::<_, ()>(1)), Ok(1));
        assert_eq!(len(), 1);
    }

    fn layout(n: usize) -> Layout {
        Layout {
            types: vec![0; n],
            num_types: 1,
            modes: vec![0],
            map: vec![0; 64],
        }
    }

    fn key(n: usize) -> ReclusterKey {
        ReclusterKey {
            layout: layout(n),
            scratch: false,
            params: [1, 2, 3, 4, 5],
        }
    }

    fn outcome(ok: bool) -> Result<Layout, Error> {
        if ok {
            Ok(layout(3))
        } else {
            Err(Error::AllocationFailed)
        }
    }

    #[test]
    fn recluster_memoizes_by_key_and_forgets_errors() {
        let memo = LayoutMemo::default();
        let calls = core::cell::Cell::new(0u32);
        let run = |k: ReclusterKey, ok: bool| {
            memo.recluster(k, || {
                calls.set(calls.get().saturating_add(1));
                outcome(ok)
            })
        };
        assert_eq!(run(key(4), false), Err(Error::AllocationFailed));
        assert_eq!(run(key(4), false), Err(Error::AllocationFailed));
        assert_eq!(calls.get(), 2, "errors are recomputed, never stored");
        assert_eq!(run(key(4), true), Ok(layout(3)));
        assert_eq!(run(key(4), false), Ok(layout(3)), "hit ignores compute");
        assert_eq!(calls.get(), 3);
        let mut other = key(4);
        other.scratch = true;
        assert_eq!(run(other, true), Ok(layout(3)));
        assert_eq!(calls.get(), 4, "scratch is part of the key");
        assert_eq!(run(key(5), true), Ok(layout(3)));
        assert_eq!(calls.get(), 5, "layout is part of the key");
    }

    #[test]
    fn recluster_does_not_keep_results_over_the_byte_budget() {
        let memo = LayoutMemo::default();
        let calls = core::cell::Cell::new(0u32);
        for _ in 0..2 {
            let out = memo.recluster(key(1), || {
                calls.set(calls.get().saturating_add(1));
                Ok(layout(LAYOUT_BYTES))
            });
            assert_eq!(out.map(|l| l.types.len()), Ok(LAYOUT_BYTES));
        }
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn recluster_waiters_share_one_computation() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let memo = LayoutMemo::default();
        let calls = AtomicU32::new(0);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (started_tx, release_rx) = (Mutex::new(started_tx), Mutex::new(release_rx));
        // The first caller blocks inside the computation until released; any
        // other caller must wait for its result instead of computing.
        let compute = || {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                started_tx.lock().unwrap().send(()).unwrap();
                release_rx.lock().unwrap().recv().unwrap();
            }
            Ok(layout(9))
        };
        std::thread::scope(|s| {
            let first = s.spawn(|| memo.recluster(key(2), compute));
            started_rx.recv().unwrap();
            let second = s.spawn(|| memo.recluster(key(2), compute));
            std::thread::sleep(std::time::Duration::from_millis(100));
            release_tx.send(()).unwrap();
            assert_eq!(first.join().unwrap(), Ok(layout(9)));
            assert_eq!(second.join().unwrap(), Ok(layout(9)));
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
