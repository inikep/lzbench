// SPDX-License-Identifier: MIT
//! A bounded parallel map: at most `threads` scoped workers take items in
//! order from a shared counter; results are returned in item order, so the
//! output does not depend on the thread count or on scheduling.

use crate::types::Error;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest default worker count.
const DEFAULT_CAP: usize = 8;

thread_local! {
    /// The worker count that a request of 0 resolves to on this thread while
    /// a [`Scoped`] guard is alive (0: no guard).
    static SCOPED: Cell<usize> = const { Cell::new(0) };
}

/// While alive, a request of 0 threads on this thread resolves to the given
/// count instead of the available parallelism. Dropping restores the
/// previous setting, so guards nest.
pub(crate) struct Scoped {
    previous: usize,
}

impl Scoped {
    /// Sets the count for this thread (0: leave the default in place).
    pub(crate) fn new(threads: u32) -> Self {
        let count = usize::try_from(threads).unwrap_or(1);
        Self {
            previous: SCOPED.replace(count),
        }
    }
}

impl Drop for Scoped {
    fn drop(&mut self) {
        SCOPED.set(self.previous);
    }
}

/// The worker count for a requested `threads` (0: the count of the
/// innermost [`Scoped`] guard, else the available parallelism, at most 8).
pub(super) fn resolve(threads: u32) -> usize {
    if threads == 0 {
        let scoped = SCOPED.get();
        if scoped > 0 {
            return scoped;
        }
        return std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(DEFAULT_CAP);
    }
    usize::try_from(threads).unwrap_or(1).max(1)
}

/// `f` of every item, in item order, on at most `threads` threads. The
/// error of the first failing item (in item order) wins.
///
/// # Errors
/// The first error of `f`, or [`Error::InvariantViolated`] if a worker panicked.
pub(super) fn map<T, R, F>(items: &[T], threads: usize, f: F) -> Result<Vec<R>, Error>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R, Error> + Sync,
{
    let workers = threads.min(items.len());
    if workers <= 1 {
        return items.iter().map(&f).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done: Vec<(usize, Result<R, Error>)> = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(i) else {
                return done;
            };
            done.push((i, f(item)));
        }
    };
    let mut slots: Vec<Option<Result<R, Error>>> = (0..items.len()).map(|_| None).collect();
    let finished = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            // Workers drain one shared counter, so fewer workers than asked
            // for (the OS refused a thread) give the same results.
            match std::thread::Builder::new().spawn_scoped(scope, work) {
                Ok(handle) => handles.push(handle),
                Err(_) if handles.is_empty() => return Err(Error::AllocationFailed),
                Err(_) => break,
            }
        }
        Ok(handles
            .into_iter()
            .map(std::thread::ScopedJoinHandle::join)
            .collect::<Vec<_>>())
    })?;
    for part in finished {
        let part = part.map_err(|_| Error::InvariantViolated("worker panicked"))?;
        for (i, r) in part {
            if let Some(slot) = slots.get_mut(i) {
                *slot = Some(r);
            }
        }
    }
    slots
        .into_iter()
        .map(|s| s.unwrap_or(Err(Error::InvariantViolated("missing result"))))
        .collect()
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    #[test]
    fn keeps_order() {
        let items: Vec<u64> = (0..100).collect();
        for threads in [1, 2, 4, 16] {
            let out = map(&items, threads, |&x| Ok(x.wrapping_mul(3))).unwrap();
            assert_eq!(out, items.iter().map(|x| x * 3).collect::<Vec<_>>());
        }
        let err = map(&items, 4, |&x| {
            if x % 10 == 7 {
                Err(Error::InvariantViolated("bad"))
            } else {
                Ok(x)
            }
        });
        assert_eq!(err, Err(Error::InvariantViolated("bad")));
        assert!(resolve(0) >= 1 && resolve(0) <= 8);
        assert_eq!(resolve(3), 3);
    }

    #[test]
    fn a_panicking_worker_is_reported_as_an_error() {
        let items: Vec<u32> = (0..8).collect();
        let out = map(&items, 4, |&x| {
            assert_ne!(x, 5, "worker failure under test");
            Ok(x)
        });
        assert_eq!(out, Err(Error::InvariantViolated("worker panicked")));
    }
}

#[cfg(test)]
mod scoped_tests {
    use super::{Scoped, resolve};

    #[test]
    fn scoped_guard_sets_nests_and_restores_the_default_count() {
        let default = resolve(0);
        assert!((1..=8).contains(&default));
        {
            let _one = Scoped::new(1);
            assert_eq!(resolve(0), 1);
            assert_eq!(resolve(5), 5, "an explicit count wins");
            {
                let _three = Scoped::new(3);
                assert_eq!(resolve(0), 3);
            }
            assert_eq!(resolve(0), 1);
            let _none = Scoped::new(0);
            assert_eq!(resolve(0), default, "0 leaves the default in place");
        }
        assert_eq!(resolve(0), default);
    }
}
