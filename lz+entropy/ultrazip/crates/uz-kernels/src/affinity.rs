//! Best-effort, thread-local placement for a single archive operation.

use std::marker::PhantomData;
use std::sync::OnceLock;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as os;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as os;

// One Windows processor group, or the Linux cpu_set_t size.
const WORDS: usize = if cfg!(target_os = "linux") { 16 } else { 1 };
type Mask = [u64; WORDS];

fn count(mask: &Mask) -> usize {
    mask.iter().map(|word| word.count_ones() as usize).sum()
}

#[derive(Debug)]
struct Topology {
    online: Mask,
    performance: Mask,
    /// One logical CPU of each performance core, or all of 'performance' if the siblings are unknown.
    physical: Mask,
}

impl Topology {
    #[cfg(any(test, windows, target_os = "linux"))]
    fn hybrid(online: Mask, mut performance: Mask) -> Option<Self> {
        for (fast, active) in performance.iter_mut().zip(online) {
            *fast &= active;
        }
        (performance != online && count(&performance) != 0)
            .then_some(Self { online, performance, physical: performance })
    }

    /// Record one logical CPU per performance core. An empty result keeps every sibling.
    #[cfg(any(test, windows, target_os = "linux"))]
    fn with_physical(mut self, mut physical: Mask) -> Self {
        for (first, fast) in physical.iter_mut().zip(self.performance) {
            *first &= fast;
        }
        if count(&physical) != 0 {
            self.physical = physical;
        }
        self
    }

    fn preference(&'static self, threads: usize, allowed: Mask) -> CorePreference {
        // A narrower mask belongs to the caller, even if it includes some P-cores.
        if threads == 0 || threads >= count(&self.online) || allowed != self.online {
            return CorePreference::default();
        }
        // Two busy threads on one core slow each other down, so spread the workers over the cores
        // while there are enough. A lone worker has no such rival and keeps every sibling.
        let cores = if (2..=count(&self.physical)).contains(&threads) {
            &self.physical
        } else {
            &self.performance
        };
        let placement = Some(Placement { online: &self.online, cores });
        if threads <= count(&self.performance) {
            CorePreference { workers: placement, coordinator_only: None }
        } else {
            CorePreference { workers: None, coordinator_only: placement }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Placement<'a> {
    online: &'a Mask,
    cores: &'a Mask,
}

/// Placement for the entire job. Copy this to workers before narrowing any thread's mask.
/// The default leaves scheduling entirely to the OS.
#[derive(Clone, Copy, Debug, Default)]
pub struct CorePreference {
    workers: Option<Placement<'static>>,
    coordinator_only: Option<Placement<'static>>,
}

impl CorePreference {
    /// Use the original thread request, before memory or segment count limits the worker pool.
    /// Automatic (zero), full-width, portable and already pinned jobs keep their affinity.
    pub fn for_threads(threads: usize) -> Self {
        static TOPOLOGY: OnceLock<Option<Topology>> = OnceLock::new();
        if threads == 0
            || !cfg!(any(
                all(any(windows, target_os = "linux"), target_arch = "x86_64", target_feature = "avx2"),
                all(target_arch = "aarch64", target_os = "linux")
            ))
        {
            return Self::default();
        }
        let Some(topology) = TOPOLOGY.get_or_init(os::detect) else {
            return Self::default();
        };
        if threads >= count(&topology.online) {
            return Self::default();
        }
        os::current().map(|mask| topology.preference(threads, mask)).unwrap_or_default()
    }

    /// Hold on the caller and each worker when the whole job fits on performance cores.
    #[must_use]
    pub fn worker(self) -> impl Drop {
        Guard::apply(self.workers)
    }

    /// For wider jobs, hold only on the serial coordinator **after** it has spawned the pool.
    /// Linux children inherit the calling thread's affinity.
    #[must_use]
    pub fn coordinator(self) -> impl Drop {
        Guard::apply(self.coordinator_only)
    }
}

// The only mask we ever replace is exactly 'online'. Restore it on the same thread, and
// leave a new pin set by the caller during the operation alone.
struct Guard<'a>(Option<Placement<'a>>, PhantomData<*mut ()>);

impl<'a> Guard<'a> {
    fn apply(placement: Option<Placement<'a>>) -> Self {
        Self(placement.filter(|p| os::replace(p.online, p.cores)), PhantomData)
    }
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if let Some(p) = self.0 {
            os::replace(p.cores, p.online);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod os {
    use super::{Mask, Topology};
    pub(super) fn detect() -> Option<Topology> {
        None
    }
    pub(super) fn current() -> Option<Mask> {
        None
    }
    pub(super) fn replace(_: &Mask, _: &Mask) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn mask(bits: u64) -> Mask {
        let mut m = [0; WORDS];
        m[0] = bits;
        m
    }

    #[test]
    fn only_a_proper_nonempty_online_subset_is_hybrid() {
        assert!(Topology::hybrid(mask(15), mask(15)).is_none());
        assert!(Topology::hybrid(mask(15), mask(16)).is_none());
        assert_eq!(Topology::hybrid(mask(15), mask(19)).unwrap().performance, mask(3));
    }

    #[test]
    fn honor_requested_width_and_explicit_pins() {
        static HYBRID: Topology = Topology { online: mask(15), performance: mask(3), physical: mask(3) };
        for (threads, allowed) in [(0, 15), (4, 15), (16, 15), (1, 12), (1, 5), (1, 3)] {
            let p = HYBRID.preference(threads, mask(allowed));
            assert!(p.workers.is_none() && p.coordinator_only.is_none());
        }
        for threads in [1, 2] {
            let p = HYBRID.preference(threads, mask(15));
            assert!(p.workers.is_some() && p.coordinator_only.is_none());
        }
        let p = HYBRID.preference(3, mask(15));
        assert!(p.workers.is_none() && p.coordinator_only.is_some());
    }

    #[test]
    fn workers_use_separate_cores_while_there_are_enough() {
        // Three performance cores with two siblings each, and two efficiency cores.
        static HYBRID: Topology = Topology { online: mask(255), performance: mask(63), physical: mask(21) };
        for (threads, cores) in [(1, 63), (2, 21), (3, 21), (4, 63), (6, 63)] {
            let p = HYBRID.preference(threads, mask(255));
            assert_eq!(p.workers.map(|w| *w.cores), Some(mask(cores)), "{threads} threads");
            assert!(p.coordinator_only.is_none());
        }
        let p = HYBRID.preference(7, mask(255));
        assert!(p.workers.is_none());
        assert_eq!(p.coordinator_only.map(|w| *w.cores), Some(mask(63)));
        for (threads, allowed) in [(0, 255), (8, 255), (2, 63), (2, 21), (2, 192)] {
            let p = HYBRID.preference(threads, mask(allowed));
            assert!(p.workers.is_none() && p.coordinator_only.is_none());
        }
    }

    #[test]
    fn physical_cpus_stay_inside_the_performance_class() {
        let t = || Topology::hybrid(mask(15), mask(3)).unwrap();
        assert_eq!(t().physical, mask(3));
        assert_eq!(t().with_physical(mask(5)).physical, mask(1));
        assert_eq!(t().with_physical(mask(12)).physical, mask(3));
    }

    #[test]
    fn host_topology_and_restore() {
        let before = os::current();
        for threads in [1, 2] {
            let p = CorePreference::for_threads(threads);
            eprintln!("placement for {threads}: {p:x?}");
            {
                let _guard = p.worker();
                let during = os::current();
                assert_eq!(during, p.workers.map(|w| *w.cores).or(before));
                let nested = CorePreference::for_threads(threads);
                assert!(nested.workers.is_none());
                drop(nested.worker());
                assert_eq!(os::current(), during);
            }
            assert_eq!(os::current(), before);
        }
    }
}
