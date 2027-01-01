//! Minimal fork-join thread team for the multi-threaded suffix-array construction.
//!
//! `libsais` runs its OpenMP passes as many short parallel regions (one or two per induction
//! block). Spawning threads per region would cost far more than the work, so [`with_team`] spawns
//! `threads - 1` scoped workers once per call and [`Team::run`] hands each region to them through
//! a spinning epoch counter (then `yield`, then `park`, like the GNU OpenMP wait policy). The
//! calling thread always executes thread number `0` itself. Zero dependencies: only `std`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::thread::{self, Thread};

/// Busy-wait iterations before a waiting thread starts yielding its core.
const SPIN_LIMIT: u32 = 1 << 14;
/// `yield_now` iterations before an idle worker parks.
const YIELD_LIMIT: u32 = 1 << 8;

/// A parallel region: called once with every thread number `0..threads`.
pub(crate) type Job<'a> = dyn Fn(usize) + Sync + 'a;

struct Shared {
    /// Incremented by the caller to publish a new job.
    epoch: AtomicUsize,
    /// Number of workers that finished the current job.
    done: AtomicUsize,
    /// Points to a `&Job` living on the caller's stack for the duration of [`Team::run`].
    job: AtomicPtr<()>,
    exit: AtomicBool,
    panicked: AtomicBool,
    /// `sleeping[w]`: worker `w + 1` is (about to be) parked.
    sleeping: Vec<AtomicBool>,
}

/// Handle used by the calling thread to run parallel regions on the team.
pub(crate) struct Team<'s> {
    threads: usize,
    shared: Option<&'s Shared>,
    workers: Vec<Thread>,
}

impl Team<'_> {
    /// Number of threads (including the caller) that execute every job.
    #[inline]
    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `job(tid)` for every `tid` in `0..threads` (the caller runs `tid == 0`) and returns
    /// once all of them finished. All writes made by a job happen-before the return of `run`, and
    /// everything written before `run` is visible to the job.
    pub(crate) fn run(&self, job: &Job<'_>) {
        let Some(shared) = self.shared else {
            job(0);
            return;
        };
        let job_ref: &Job<'_> = job;
        shared.done.store(0, Ordering::Relaxed);
        shared.job.store((&raw const job_ref).cast_mut().cast::<()>(), Ordering::Relaxed);
        shared.epoch.fetch_add(1, Ordering::SeqCst);
        for (w, worker) in self.workers.iter().enumerate() {
            if shared.sleeping[w].load(Ordering::SeqCst) {
                worker.unpark();
            }
        }

        /// Waits for the workers even while unwinding: they borrow `job_ref` from this frame.
        struct WaitGuard<'a>(&'a Shared, usize);
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let mut spins = 0u32;
                while self.0.done.load(Ordering::Acquire) != self.1 {
                    if spins < SPIN_LIMIT {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        thread::yield_now();
                    }
                }
            }
        }
        {
            let _wait = WaitGuard(shared, self.threads - 1);
            job(0);
        }
        assert!(!shared.panicked.load(Ordering::Relaxed), "libsais-rs worker thread panicked");
    }
}

fn worker_loop(shared: &Shared, w: usize) {
    let mut seen = 0usize;
    loop {
        let mut spins = 0u32;
        loop {
            let epoch = shared.epoch.load(Ordering::Acquire);
            if epoch != seen {
                seen = epoch;
                break;
            }
            if shared.exit.load(Ordering::Acquire) {
                return;
            }
            if spins < SPIN_LIMIT {
                spins += 1;
                std::hint::spin_loop();
            } else if spins < SPIN_LIMIT + YIELD_LIMIT {
                spins += 1;
                thread::yield_now();
            } else {
                shared.sleeping[w].store(true, Ordering::SeqCst);
                if shared.epoch.load(Ordering::SeqCst) == seen && !shared.exit.load(Ordering::SeqCst) {
                    thread::park();
                }
                shared.sleeping[w].store(false, Ordering::SeqCst);
            }
        }
        let job_ptr = shared.job.load(Ordering::Relaxed).cast::<&Job<'_>>().cast_const();
        // SAFETY: `job_ptr` was published (Release via the SeqCst epoch increment, observed by the
        // Acquire load above) by `Team::run`, which keeps the pointed-to `&Job` alive on its stack
        // until every worker incremented `done` for this epoch (see `WaitGuard`).
        let job = unsafe { *job_ptr };
        if catch_unwind(AssertUnwindSafe(|| job(w + 1))).is_err() {
            shared.panicked.store(true, Ordering::Relaxed);
        }
        shared.done.fetch_add(1, Ordering::Release);
    }
}

/// Runs `f` with a team of `threads` threads (`threads <= 1`: no worker is spawned and every
/// job runs inline on the caller).
pub(crate) fn with_team<R>(threads: usize, f: impl FnOnce(&Team<'_>) -> R) -> R {
    if threads <= 1 {
        return f(&Team { threads: 1, shared: None, workers: Vec::new() });
    }
    let shared = Shared {
        epoch: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        job: AtomicPtr::new(std::ptr::null_mut()),
        exit: AtomicBool::new(false),
        panicked: AtomicBool::new(false),
        sleeping: (1..threads).map(|_| AtomicBool::new(false)).collect(),
    };
    thread::scope(|s| {
        let shared = &shared;
        let workers: Vec<Thread> =
            (1..threads).map(|tid| s.spawn(move || worker_loop(shared, tid - 1)).thread().clone()).collect();

        /// Stops the workers when `f` returns or unwinds (the scope joins them afterwards).
        struct ExitGuard<'a>(&'a Shared, &'a [Thread]);
        impl Drop for ExitGuard<'_> {
            fn drop(&mut self) {
                self.0.exit.store(true, Ordering::SeqCst);
                for worker in self.1 {
                    worker.unpark();
                }
            }
        }
        let _exit = ExitGuard(shared, &workers);
        f(&Team { threads, shared: Some(shared), workers: workers.clone() })
    })
}

/// Most threads a team runs. [`with_team`] sizes its wake flags and workers by the count it is
/// given, so a huge request must never reach it; the inverse BWT caps at the same count.
pub(crate) const MAX_THREADS: usize = 64;

/// Resolves a requested thread count (`0` = all available cores), capped at [`MAX_THREADS`].
pub(crate) fn resolve_threads(threads: usize) -> usize {
    match threads {
        0 => thread::available_parallelism().map_or(1, std::num::NonZero::get),
        n => n,
    }
    .min(MAX_THREADS)
}

/// Raw pointer that may be shared with the team; every access site documents why it is disjoint
/// from the other threads' accesses or ordered by [`Team::run`].
#[derive(Clone, Copy)]
pub(crate) struct SPtr<T>(pub(crate) *mut T);

// SAFETY: `SPtr` is only a carrier; dereferences happen in `unsafe` blocks that justify
// exclusivity (disjoint index ranges per thread, or reads of data finalized by an earlier `run`).
unsafe impl<T> Send for SPtr<T> {}
// SAFETY: see the `Send` impl above.
unsafe impl<T> Sync for SPtr<T> {}

impl<T> SPtr<T> {
    #[inline(always)]
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

/// Splits `0..len` into `parts` contiguous blocks like `libsais` (`stride = (len / parts) & -16`,
/// the last block takes the rest); returns `(start, size)` of block `part`.
#[inline]
pub(crate) fn block_range(len: usize, parts: usize, part: usize) -> (usize, usize) {
    let stride = (len / parts) & !15;
    let start = part * stride;
    let size = if part + 1 < parts { stride } else { len - start };
    (start, size)
}

#[cfg(test)]
mod tests {
    use super::{MAX_THREADS, resolve_threads};

    #[test]
    fn resolve_threads_caps_the_count() {
        assert_eq!(resolve_threads(1), 1);
        assert_eq!(resolve_threads(3), 3);
        assert_eq!(resolve_threads(MAX_THREADS), MAX_THREADS);
        assert_eq!(resolve_threads(MAX_THREADS + 1), MAX_THREADS);
        assert_eq!(resolve_threads(usize::MAX), MAX_THREADS);
        assert!((1..=MAX_THREADS).contains(&resolve_threads(0)));
    }
}
