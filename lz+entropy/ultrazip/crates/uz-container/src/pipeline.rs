//! Ordered pipeline within a memory bound: the calling thread reads the items and writes the
//! results, in order; worker threads do the heavy step in between, in any order.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Condvar, Mutex};
use std::thread;

use uz_kernels::{CorePreference, Result};

use crate::reader::{lock_unpoison, wait_unpoison};

/// What [`run_ordered`] may use.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// Threads that run `work`. With one, the calling thread does everything.
    pub(crate) workers: usize,
    /// Based on the outer request, even when only a few items fit in memory.
    pub(crate) affinity: CorePreference,
    /// Bytes an item counts for, from the call of `next` until its result is ready: the item and
    /// all that `work` allocates. No result may hold more.
    pub(crate) item_bytes: usize,
    /// Bytes for the items and the results that wait, together. One item alone always runs.
    pub(crate) total_bytes: usize,
}

/// How one item ended: a result and the bytes it holds, an error, or a panic.
type Outcome<R> = thread::Result<Result<(R, usize)>>;

struct State<T, R> {
    queue: VecDeque<(usize, T)>,
    /// Finished items, by number, until their turn to be written.
    ready: BTreeMap<usize, Outcome<R>>,
    stop: bool,
}

impl<T, R> State<T, R> {
    /// Whether one more item fits beside the `live` ones. A finished item only counts for its
    /// result, so a slow one does not stop the others while the memory lasts. One item may wait
    /// for the next free worker.
    fn has_room(&self, live: usize, limits: &Limits) -> bool {
        if live == 0 {
            return true;
        }
        let busy = live - self.ready.len();
        let waiting: usize = self
            .ready
            .values()
            .map(|outcome| {
                if let Ok(Ok((_, bytes))) = outcome {
                    *bytes
                } else {
                    0
                }
            })
            .sum();
        busy <= limits.workers
            && (busy + 1)
                .saturating_mul(limits.item_bytes)
                .saturating_add(waiting)
                <= limits.total_bytes
    }
}

struct Shared<T, R> {
    state: Mutex<State<T, R>>,
    /// An item was queued, or `stop` was set.
    queued: Condvar,
    /// An item was finished.
    finished: Condvar,
}

/// Sends the workers home however the calling thread leaves: done, on an error, or unwinding.
/// The scope joins them, so without this it would never end.
struct StopOnDrop<'a, T, R>(&'a Shared<T, R>);

impl<T, R> Drop for StopOnDrop<'_, T, R> {
    fn drop(&mut self) {
        lock_unpoison(&self.0.state).stop = true;
        self.0.queued.notify_all();
    }
}

/// Calls its closure when the thread that owns it panics.
///
/// The pipelines of the scheduler and of the reader keep one in each of their threads, with a closure that
/// ends the pipeline: the others would wait forever for the segment of the one that is gone, and the scope
/// waits for them. Declare it first, so that it drops last, when its thread holds no lock.
pub(crate) struct EndOnPanic<F: Fn()>(pub(crate) F);

impl<F: Fn()> Drop for EndOnPanic<F> {
    fn drop(&mut self) {
        if thread::panicking() {
            (self.0)();
        }
    }
}

fn run_worker<T, R>(shared: &Shared<T, R>, work: &(impl Fn(T) -> Result<(R, usize)> + Sync)) {
    loop {
        let mut st = lock_unpoison(&shared.state);
        let (number, item) = loop {
            if st.stop {
                return;
            }
            if let Some(job) = st.queue.pop_front() {
                break job;
            }
            st = wait_unpoison(&shared.queued, st);
        };
        drop(st);
        // The calling thread raises a panic again when the turn of the item comes.
        let outcome = catch_unwind(AssertUnwindSafe(|| work(item)));
        lock_unpoison(&shared.state).ready.insert(number, outcome);
        shared.finished.notify_one();
    }
}

/// Runs `work` on each item of `next` and gives the results to `emit` in the order of the items.
///
/// `next` and `emit` run on the calling thread. `work` returns its result and the bytes that
/// result holds; it runs on the workers, or on the calling thread when `limits` allow one worker
/// or the build has no `multi-thread`.
///
/// # Errors
///
/// The first error in the order of the items, whatever the number of workers: the items before it
/// are emitted, none after it. An error of `next` ends the input, so it comes last.
///
/// # Panics
///
/// A panic of `work` goes on in the calling thread, in the turn of its item.
pub(crate) fn run_ordered<T: Send, R: Send>(
    limits: Limits,
    mut next: impl FnMut() -> Result<Option<T>>,
    work: impl Fn(T) -> Result<(R, usize)> + Sync,
    mut emit: impl FnMut(R) -> Result<()>,
) -> Result<()> {
    let _cores = limits.affinity.worker();
    if !cfg!(feature = "multi-thread") || limits.workers <= 1 {
        while let Some(item) = next()? {
            let (result, _) = work(item)?;
            emit(result)?;
        }
        return Ok(());
    }

    let shared = Shared {
        state: Mutex::new(State {
            queue: VecDeque::new(),
            ready: BTreeMap::new(),
            stop: false,
        }),
        queued: Condvar::new(),
        finished: Condvar::new(),
    };
    thread::scope(|scope| {
        let _stop = StopOnDrop(&shared);
        for _ in 0..limits.workers {
            scope.spawn(|| {
                let _cores = limits.affinity.worker();
                run_worker(&shared, &work);
            });
        }
        let _coordinator = limits.affinity.coordinator();
        // The items `written..read` are live. `input_end` is how `next` ended, once it did.
        let (mut read, mut written) = (0usize, 0usize);
        let mut input_end = None;
        loop {
            let mut st = lock_unpoison(&shared.state);
            if let Some(outcome) = st.ready.remove(&written) {
                drop(st);
                let (result, _) = outcome.unwrap_or_else(|panic| resume_unwind(panic))?;
                emit(result)?;
                written += 1;
            } else if input_end.is_none() && st.has_room(read - written, &limits) {
                drop(st);
                match next() {
                    Ok(Some(item)) => {
                        lock_unpoison(&shared.state).queue.push_back((read, item));
                        shared.queued.notify_one();
                        read += 1;
                    }
                    Ok(None) => input_end = Some(Ok(())),
                    Err(e) => input_end = Some(Err(e)),
                }
            } else if read == written
                && let Some(end) = input_end.take()
            {
                return end;
            } else {
                drop(wait_unpoison(&shared.finished, st));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc;
    use std::time::Duration;

    use uz_kernels::Error;

    use super::*;

    /// Fails, rather than hangs, when `run` never ends.
    fn within_a_minute<O: Send + 'static>(run: impl FnOnce() -> O + Send + 'static) -> O {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || tx.send(run()));
        rx.recv_timeout(Duration::from_secs(60))
            .expect("the pipeline hangs, or its test panicked")
    }

    /// Room for the workers and nothing more.
    fn limits(workers: usize) -> Limits {
        Limits {
            workers,
            affinity: CorePreference::default(),
            item_bytes: 10,
            total_bytes: 10 * workers,
        }
    }

    fn error(i: usize) -> Error {
        Error::InvalidInput(format!("item {i}"))
    }

    /// Up to 1.2 ms, so that items often end before the ones read earlier.
    fn uneven_work(i: usize) {
        thread::sleep(Duration::from_micros((i * 7919 % 5) as u64 * 300));
    }

    #[test]
    fn results_come_in_the_order_of_the_items() {
        for workers in [1usize, 2, 3, 8] {
            for n in [0usize, 1, 2, 7, 60] {
                let out = within_a_minute(move || {
                    let (mut input, mut out) = (0..n, Vec::new());
                    run_ordered(
                        limits(workers),
                        || Ok(input.next()),
                        |i| {
                            uneven_work(i);
                            Ok((i * i, 3))
                        },
                        |r| {
                            out.push(r);
                            Ok(())
                        },
                    )
                    .unwrap();
                    out
                });
                assert_eq!(
                    out,
                    (0..n).map(|i| i * i).collect::<Vec<_>>(),
                    "{workers} workers, {n} items"
                );
            }
        }
    }

    #[test]
    fn items_and_waiting_results_stay_within_the_total() {
        // Items of 10 bytes, results of 0 to 9. The last total does not even hold one item, which
        // then runs alone.
        for (workers, total_bytes) in [(4usize, 40usize), (4, 57), (3, 1000), (4, 5)] {
            let peak = within_a_minute(move || {
                let (held, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let mut input = 0..80usize;
                run_ordered(
                    Limits {
                        workers,
                        affinity: CorePreference::default(),
                        item_bytes: 10,
                        total_bytes,
                    },
                    || {
                        let item = input.next();
                        if item.is_some() {
                            peak.fetch_max(held.fetch_add(10, SeqCst) + 10, SeqCst);
                        }
                        Ok(item)
                    },
                    |i| {
                        uneven_work(i);
                        held.fetch_sub(10 - i % 10, SeqCst);
                        Ok((i, i % 10))
                    },
                    |i| {
                        held.fetch_sub(i % 10, SeqCst);
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(held.load(SeqCst), 0);
                peak.load(SeqCst)
            });
            assert!(
                peak <= total_bytes.max(10),
                "{workers} workers held {peak} of {total_bytes} bytes"
            );
        }
    }

    #[cfg(feature = "multi-thread")]
    #[test]
    fn a_slow_item_does_not_stop_the_others() {
        // Item 0 ends once item 30 is done, so all the items between must run beside it: two at
        // work take 20 bytes, up to 30 results of one byte wait.
        within_a_minute(|| {
            let (tx, rx) = mpsc::channel();
            let rx = Mutex::new(rx);
            let mut input = 0..40usize;
            run_ordered(
                Limits {
                    workers: 2,
                    affinity: CorePreference::default(),
                    item_bytes: 10,
                    total_bytes: 50,
                },
                || Ok(input.next()),
                |i| {
                    match i {
                        0 => lock_unpoison(&rx).recv().unwrap(),
                        30 => tx.send(()).unwrap(),
                        _ => {}
                    }
                    Ok((i, 1))
                },
                |_| Ok(()),
            )
            .unwrap();
        });
    }

    #[test]
    fn the_first_error_in_item_order_wins() {
        for workers in [1usize, 4] {
            let (err, emitted) = within_a_minute(move || {
                let (mut input, mut emitted) = (0..50usize, Vec::new());
                let err = run_ordered(
                    limits(workers),
                    || Ok(input.next()),
                    |i| match i {
                        0..5 => Ok((i, 1)),
                        // Later than the errors of the items after it.
                        5 => {
                            thread::sleep(Duration::from_millis(30));
                            Err(error(5))
                        }
                        _ => Err(error(i)),
                    },
                    |i| {
                        emitted.push(i);
                        Ok(())
                    },
                )
                .unwrap_err();
                (err.to_string(), emitted)
            });
            assert!(err.ends_with("item 5"), "{workers} workers: {err}");
            assert_eq!(emitted, [0, 1, 2, 3, 4], "{workers} workers");
        }
    }

    #[test]
    fn errors_of_next_and_emit_end_the_run() {
        for workers in [1usize, 4] {
            let (err, calls, emitted) = within_a_minute(move || {
                let (mut calls, mut emitted) = (0usize, Vec::new());
                let err = run_ordered(
                    limits(workers),
                    || {
                        calls += 1;
                        if calls == 8 {
                            Err(error(7))
                        } else {
                            Ok(Some(calls - 1))
                        }
                    },
                    |i| {
                        uneven_work(i);
                        Ok((i, 1))
                    },
                    |i| {
                        emitted.push(i);
                        Ok(())
                    },
                )
                .unwrap_err();
                (err.to_string(), calls, emitted)
            });
            assert!(err.ends_with("item 7"), "{workers} workers: {err}");
            assert_eq!(calls, 8, "next is not called after its error");
            assert_eq!(emitted, [0, 1, 2, 3, 4, 5, 6], "{workers} workers");

            let (err, emitted) = within_a_minute(move || {
                let (mut input, mut emitted) = (0..50usize, Vec::new());
                let err = run_ordered(
                    limits(workers),
                    || Ok(input.next()),
                    |i| Ok((i, 1)),
                    |i| {
                        if i == 3 {
                            return Err(error(3));
                        }
                        emitted.push(i);
                        Ok(())
                    },
                )
                .unwrap_err();
                (err.to_string(), emitted)
            });
            assert!(err.ends_with("item 3"), "{workers} workers: {err}");
            assert_eq!(emitted, [0, 1, 2], "{workers} workers");
        }
    }

    #[test]
    fn a_panic_in_any_step_reaches_the_caller() {
        for workers in [1usize, 4] {
            for step in ["next", "work", "emit"] {
                let message = within_a_minute(move || {
                    let boom =
                        |here: &str, i: usize| assert!(here != step || i != 4, "boom in {here}");
                    let mut input = 0..20usize;
                    let run = catch_unwind(AssertUnwindSafe(|| {
                        run_ordered(
                            limits(workers),
                            || {
                                let item = input.next();
                                boom("next", item.unwrap_or(0));
                                Ok(item)
                            },
                            |i| {
                                boom("work", i);
                                Ok((i, 1))
                            },
                            |i| {
                                boom("emit", i);
                                Ok(())
                            },
                        )
                    }));
                    *run.unwrap_err().downcast::<String>().unwrap()
                });
                assert!(
                    message.contains(&format!("boom in {step}")),
                    "{workers} workers: {message}"
                );
            }
        }
    }
}
