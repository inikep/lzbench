// SPDX-License-Identifier: MIT
//! A fixed pool of scoped worker threads that maps a function over indices.

use crate::EncodeError;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Stack size of every worker thread, fixed so behavior does not depend on the platform default.
const WORKER_STACK: usize = 32 << 20;

pub(super) fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// `f(0)`, ..., `f(count - 1)` on up to `threads` worker threads, in index
/// order. Which thread runs which index does not change the results.
///
/// # Errors
///
/// [`EncodeError::Worker`] if no thread could be started or one panicked.
pub(super) fn map<T, F>(count: usize, threads: usize, f: F) -> Result<Vec<T>, EncodeError>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<T>>> = Mutex::new((0..count).map(|_| None).collect());
    let workers = threads.clamp(1, count.max(1));
    let work = || loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= count {
            return;
        }
        let value = f(index);
        if let Some(slot) = lock(&results).get_mut(index) {
            *slot = Some(value);
        }
    };
    let mut failure: Option<EncodeError> = None;
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            match thread::Builder::new()
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, work)
            {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        if handles.is_empty() {
            failure = Some(EncodeError::Worker("could not start a worker thread"));
        }
        for handle in handles {
            if handle.join().is_err() && failure.is_none() {
                failure = Some(EncodeError::Worker("a worker thread panicked"));
            }
        }
    });
    if let Some(e) = failure {
        return Err(e);
    }
    results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .into_iter()
        .collect::<Option<Vec<T>>>()
        .ok_or(EncodeError::Worker("a work item was not run"))
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use super::*;

    #[test]
    fn results_are_in_index_order_for_any_thread_count() {
        for threads in [1, 3, 16] {
            let out = map(10, threads, |i| i * i).unwrap();
            assert_eq!(out, (0..10).map(|i| i * i).collect::<Vec<_>>());
        }
        assert_eq!(map(0, 4, |i| i).unwrap(), Vec::<usize>::new());
    }

    #[test]
    #[allow(
        clippy::disallowed_macros,
        reason = "the test provokes a worker panic on purpose"
    )]
    fn a_panicking_item_is_reported_as_a_worker_failure() {
        let err = map(4, 2, |i| {
            assert!(i != 2, "boom");
            i
        })
        .unwrap_err();
        assert!(matches!(
            err,
            EncodeError::Worker("a worker thread panicked")
        ));
    }

    #[test]
    fn lock_recovers_from_a_poisoned_mutex() {
        let m = Mutex::new(5);
        let joined = thread::scope(|s| {
            s.spawn(|| {
                let _guard = m.lock().unwrap();
                panic!("poison");
            })
            .join()
        });
        assert!(joined.is_err());
        assert!(m.is_poisoned());
        assert_eq!(*lock(&m), 5);
    }
}
