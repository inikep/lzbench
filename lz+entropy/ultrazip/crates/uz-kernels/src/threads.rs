//! Sharing the threads of one compression or extraction between segments and codecs.

use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

/// Counts the threads of one compression or extraction that have nothing to do.
///
/// A segment worker holds a [`ThreadSlot`] while it works on a segment. A codec that can split
/// a segment takes the slots left, one per helper thread it starts, so the last segments of an
/// archive, or its only one, also use the threads that have no segment.
///
/// The count only decides how many threads run, never what they produce.
#[derive(Debug)]
pub struct SpareThreads {
    total: usize,
    free: AtomicIsize,
    active: AtomicUsize,
    helpers: AtomicUsize,
    mem_slack: AtomicUsize,
}

/// Spare memory reservation taken from a [`SpareThreads`]; given back on drop.
#[derive(Debug)]
#[must_use = "the memory slack is given back when the slot drops"]
pub struct MemSlot<'a> {
    spare: &'a SpareThreads,
    bytes: usize,
}

impl Drop for MemSlot<'_> {
    fn drop(&mut self) {
        self.spare.mem_slack.fetch_add(self.bytes, Relaxed);
    }
}

/// One thread taken from a [`SpareThreads`]; given back on drop.
#[derive(Debug)]
#[must_use = "the thread is given back when the slot drops"]
pub struct ThreadSlot<'a> {
    spare: &'a SpareThreads,
    worker: bool,
}

impl SpareThreads {
    /// Starts with `n` threads free.
    pub fn new(n: usize) -> Self {
        Self::with_mem_slack(n, 0)
    }

    /// Starts with `n` threads free and `slack_bytes` of spare memory available to helpers.
    pub fn with_mem_slack(n: usize, slack_bytes: usize) -> Self {
        // Half the range leaves room for the slots given back and taken in any order.
        let n = isize::try_from(n).unwrap_or(isize::MAX).min(isize::MAX / 2);
        Self {
            total: n as usize,
            free: AtomicIsize::new(n),
            active: AtomicUsize::new(0),
            helpers: AtomicUsize::new(0),
            mem_slack: AtomicUsize::new(slack_bytes),
        }
    }

    /// Updates the spare memory pool available to helper tasks.
    pub fn set_mem_slack(&self, slack_bytes: usize) {
        self.mem_slack.store(slack_bytes, Relaxed);
    }

    /// Atomically reserves `bytes` from the spare memory pool if enough slack remains.
    pub fn try_take_mem(&self, bytes: usize) -> Option<MemSlot<'_>> {
        self.mem_slack
            .try_update(Relaxed, Relaxed, |cur| cur.checked_sub(bytes))
            .ok()
            .map(|_| MemSlot { spare: self, bytes })
    }

    /// [`SpareThreads::try_take_mem`] for what a worker can do without: only if as much stays
    /// free for each busy worker.
    pub fn try_take_surplus_mem(&self, bytes: usize) -> Option<MemSlot<'_>> {
        let keep = self.active.load(Relaxed).saturating_mul(bytes);
        self.mem_slack
            .try_update(Relaxed, Relaxed, |cur| cur.checked_sub(bytes).filter(|&left| left >= keep))
            .ok()
            .map(|_| MemSlot { spare: self, bytes })
    }

    /// Marks the calling thread as busy. It always succeeds: a helper may hold the slot this
    /// thread left free earlier, and then no other helper starts until it is given back.
    pub fn enter(&self) -> ThreadSlot<'_> {
        self.active.fetch_add(1, Relaxed);
        self.free.fetch_sub(1, Relaxed);
        ThreadSlot { spare: self, worker: true }
    }

    /// Takes a free thread for a helper, if there is one.
    pub fn try_take(&self) -> Option<ThreadSlot<'_>> {
        let free = self.free.fetch_sub(1, Relaxed) > 0;
        // Given back at once when none was free.
        let slot = ThreadSlot { spare: self, worker: false };
        if free {
            self.helpers.fetch_add(1, Relaxed);
        }
        free.then_some(slot)
    }

    /// Fair-share cap on helpers for one active segment worker so one worker cannot drain the
    /// whole pool and starve the other workers. Returns `total` when no worker called
    /// [`SpareThreads::enter`] (standalone / `spare_beside_caller` callers).
    pub fn fair_helper_cap(&self) -> usize {
        let active = self.active.load(Relaxed);
        self.total.checked_div(active).map_or(self.total, |share| share.saturating_sub(1))
    }

    /// Takes up to `max_helpers`, bounded further by [`SpareThreads::fair_helper_cap`].
    pub fn take_up_to(&self, max_helpers: usize) -> Vec<ThreadSlot<'_>> {
        let limit = max_helpers.min(self.fair_helper_cap());
        let mut slots = Vec::with_capacity(limit);
        for _ in 0..limit {
            match self.try_take() {
                Some(slot) => slots.push(slot),
                None => break,
            }
        }
        slots
    }

    /// How many times [`SpareThreads::try_take`] found a free thread.
    ///
    /// Only tests read it. Some are in other crates, so it cannot be `#[cfg(test)]`.
    pub fn helpers_started(&self) -> usize {
        self.helpers.load(Relaxed)
    }
}

impl Drop for ThreadSlot<'_> {
    fn drop(&mut self) {
        self.spare.free.fetch_add(1, Relaxed);
        if self.worker {
            self.spare.active.fetch_sub(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_only_take_threads_nobody_uses() {
        let spare = SpareThreads::new(2);
        let worker = spare.enter();
        let helper = spare.try_take().expect("one thread is free");
        assert!(spare.try_take().is_none());

        // A second worker gets a segment while the helper runs: over by one, no new helper.
        let late = spare.enter();
        drop(helper);
        assert!(spare.try_take().is_none());
        drop(late);
        drop(worker);
        let both = (spare.try_take(), spare.try_take());
        assert!(both.0.is_some() && both.1.is_some() && spare.try_take().is_none());
        assert_eq!(spare.helpers_started(), 3);
    }

    #[test]
    fn no_spare_thread_and_huge_counts() {
        assert!(SpareThreads::new(0).try_take().is_none());
        assert!(SpareThreads::new(usize::MAX).try_take().is_some());
    }

    #[test]
    fn fair_helper_cap_scales_with_active_workers() {
        let spare = SpareThreads::new(16);
        assert_eq!(spare.fair_helper_cap(), 16);
        let w1 = spare.enter();
        assert_eq!(spare.fair_helper_cap(), 15);
        let w2 = spare.enter();
        let w3 = spare.enter();
        assert_eq!(spare.fair_helper_cap(), 4);
        let rest: Vec<_> = (0..13).map(|_| spare.enter()).collect();
        assert_eq!(spare.fair_helper_cap(), 0);
        drop(rest);
        assert_eq!(spare.fair_helper_cap(), 4);
        drop((w1, w2, w3));
        assert_eq!(spare.fair_helper_cap(), 16);
    }

    #[test]
    fn take_up_to_respects_both_cap_and_fair_share() {
        let spare = SpareThreads::new(16);
        let _w1 = spare.enter();
        let _w2 = spare.enter();
        let _w3 = spare.enter();
        // fair_helper_cap == 4, max_helpers == 3 -> takes 3.
        let h1 = spare.take_up_to(3);
        assert_eq!(h1.len(), 3);
        // fair_helper_cap == 4, max_helpers == 7 -> capped at 4.
        let h2 = spare.take_up_to(7);
        assert_eq!(h2.len(), 4);
        drop((h1, h2));
        let _more: Vec<_> = (0..13).map(|_| spare.enter()).collect();
        assert!(spare.take_up_to(3).is_empty());
    }

    #[test]
    fn mem_slack_reserves_and_releases_atomically() {
        let spare = SpareThreads::with_mem_slack(4, 100);
        assert!(spare.try_take_mem(101).is_none());
        let a = spare.try_take_mem(60).expect("60 fits in 100");
        assert!(spare.try_take_mem(41).is_none());
        let b = spare.try_take_mem(40).expect("40 fits in remaining 40");
        assert!(spare.try_take_mem(1).is_none());
        drop(a);
        assert!(spare.try_take_mem(61).is_none());
        let c = spare.try_take_mem(60).expect("60 released");
        drop((b, c));
        assert!(spare.try_take_mem(100).is_some());
    }

    #[test]
    fn surplus_memory_leaves_as_much_for_each_busy_worker() {
        let spare = SpareThreads::with_mem_slack(4, 100);
        let (_one, two) = (spare.enter(), spare.enter());
        assert!(spare.try_take_surplus_mem(34).is_none(), "66 are less than two times 34");
        let first = spare.try_take_surplus_mem(30).expect("70 stay free for two workers");
        assert!(spare.try_take_surplus_mem(30).is_none(), "40 do not serve both");
        drop(two);
        let second = spare.try_take_surplus_mem(30).expect("40 stay free for one worker");
        drop((first, second));
        assert!(spare.try_take_mem(100).is_some());
    }
}
