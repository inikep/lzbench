use std::fs;

use super::{Mask, Topology, WORDS};

unsafe extern "C" {
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut Mask) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const Mask) -> i32;
}

fn cpu_list(text: &str) -> Option<Mask> {
    let cpu = |s: &str| {
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse::<usize>().ok().filter(|&n| n < WORDS * 64)
    };
    let mut mask = [0; WORDS];
    for entry in text.trim().split(',') {
        let (first, last) = entry.split_once('-').unwrap_or((entry, entry));
        let (first, last) = (cpu(first)?, cpu(last)?);
        if first > last {
            return None;
        }
        for id in first..=last {
            let bit = 1 << (id % 64);
            let word = &mut mask[id / 64];
            if *word & bit != 0 {
                return None;
            }
            *word |= bit;
        }
    }
    Some(mask)
}

fn read_list(path: &str) -> Option<Mask> {
    cpu_list(&fs::read_to_string(path).ok()?)
}

fn hybrid_pmus(online: Mask) -> Option<Topology> {
    let cores = read_list("/sys/devices/cpu_core/cpus")?;
    let atoms = read_list("/sys/devices/cpu_atom/cpus")?;
    from_pmus(online, cores, atoms)
}

fn from_pmus(online: Mask, cores: Mask, atoms: Mask) -> Option<Topology> {
    for i in 0..WORDS {
        if cores[i] & atoms[i] != 0 || (cores[i] | atoms[i]) & online[i] != online[i] {
            return None;
        }
    }
    Topology::hybrid(online, cores)
}

// Require comparable capacity data for every online CPU. Core IDs, clock speeds and
// the number of SMT siblings alone cannot tell performance and efficiency cores apart.
fn by_capacity(online: Mask, capacity: impl Fn(usize) -> Option<u32>) -> Option<Topology> {
    let mut best = 0;
    let mut performance = [0; WORDS];
    for (index, mut bits) in online.into_iter().enumerate() {
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let value = capacity(index * 64 + bit).filter(|&n| n != 0)?;
            if value > best {
                best = value;
                performance = [0; WORDS];
            }
            if value == best {
                performance[index] |= 1 << bit;
            }
        }
    }
    Topology::hybrid(online, performance)
}

/// The first CPU of each core in 'cpus'. None unless every CPU has a valid sibling list.
fn first_siblings(cpus: Mask, siblings: impl Fn(usize) -> Option<Mask>) -> Option<Mask> {
    let has = |mask: &Mask, id: usize| mask[id / 64] & (1 << (id % 64)) != 0;
    let mut first = [0; WORDS];
    for id in (0..WORDS * 64).filter(|&id| has(&cpus, id)) {
        let core = siblings(id)?;
        if !has(&core, id) {
            return None;
        }
        if !(0..id).any(|other| has(&core, other) && has(&cpus, other)) {
            first[id / 64] |= 1 << (id % 64);
        }
    }
    Some(first)
}

pub(super) fn detect() -> Option<Topology> {
    let online = read_list("/sys/devices/system/cpu/online")?;
    let topology = hybrid_pmus(online).or_else(|| {
        by_capacity(online, |id| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{id}/cpu_capacity"))
                .ok()?
                .trim()
                .parse()
                .ok()
        })
    })?;
    let physical = first_siblings(topology.performance, |id| {
        read_list(&format!("/sys/devices/system/cpu/cpu{id}/topology/thread_siblings_list"))
    });
    Some(match physical {
        Some(mask) => topology.with_physical(mask),
        None => topology,
    })
}

pub(super) fn current() -> Option<Mask> {
    let mut mask = [0; WORDS];
    // SAFETY: pid 0 is this thread and the mask is writable for exactly the given length.
    let result = unsafe { sched_getaffinity(0, size_of::<Mask>(), &mut mask) };
    (result == 0).then_some(mask)
}

pub(super) fn replace(expected: &Mask, new: &Mask) -> bool {
    if current().as_ref() != Some(expected) {
        return false;
    }
    // SAFETY: The kernel copies the given number of bytes from this live CPU bitmap.
    unsafe { sched_setaffinity(0, size_of::<Mask>(), new) == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_are_bounded_and_unambiguous() {
        let m = cpu_list("0,2-4,63-64,1023\n").unwrap();
        assert_eq!(m[0], (1 << 63) | 29);
        assert_eq!(m[1], 1);
        assert_eq!(m[15], 1 << 63);
        for bad in [
            "",
            "+1",
            "-1",
            "3-",
            "1,2,",
            "1,,2",
            "1-3,3",
            "4-2",
            "1-2-3",
            "1, 2",
            "a",
            "1024",
            "0-18446744073709551616",
        ] {
            assert!(cpu_list(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn both_pmus_must_cover_disjoint_online_cpus() {
        let online = cpu_list("0-7").unwrap();
        let cores = cpu_list("0-5").unwrap();
        let atoms = cpu_list("6-7").unwrap();
        assert_eq!(from_pmus(online, cores, atoms).unwrap().performance, cores);
        assert!(from_pmus(online, cores, cpu_list("5-7").unwrap()).is_none());
        assert!(from_pmus(online, cores, cpu_list("6").unwrap()).is_none());
        assert!(from_pmus(online, online, cpu_list("8").unwrap()).is_none());
    }

    #[test]
    fn first_siblings_need_a_valid_list_for_every_cpu() {
        let cpus = cpu_list("0-3,64-65").unwrap();
        let pairs = |id: usize| cpu_list(["0,64", "1,65", "2-3", "2-3"].get(id % 64)?);
        assert_eq!(first_siblings(cpus, pairs), cpu_list("0-2"));
        // A sibling outside 'cpus' does not hide the one that is left.
        assert_eq!(first_siblings(cpu_list("3").unwrap(), pairs), cpu_list("3"));
        assert!(first_siblings(cpus, |id| pairs(id).filter(|_| id != 2)).is_none());
        assert!(first_siblings(cpus, |_| cpu_list("0")).is_none());
    }

    #[test]
    fn restore_real_affinity_even_on_a_homogeneous_guest() {
        let Some(online) = read_list("/sys/devices/system/cpu/online") else { return };
        if current() != Some(online) || super::super::count(&online) < 2 {
            return;
        }
        let mut performance = online;
        let first = performance.iter_mut().find(|word| **word != 0).unwrap();
        *first &= *first - 1;
        let t = super::super::Placement { online: &online, cores: &performance };
        {
            let guard = super::super::Guard::apply(Some(t));
            if guard.0.is_none() {
                // Some sandboxes allow querying but forbid changing affinity.
                assert_eq!(current(), Some(online));
                return;
            }
            assert_eq!(current(), Some(performance));
            assert!(super::super::Guard::apply(Some(t)).0.is_none());
        }
        assert_eq!(current(), Some(online));
    }

    #[test]
    fn only_complete_mixed_capacities_select_a_class() {
        let online = cpu_list("0-3").unwrap();
        assert!(by_capacity(online, |_| Some(1024)).is_none());
        assert!(by_capacity(online, |id| [512, 1024].get(id).copied()).is_none());
        let t = by_capacity(online, |id| Some([512, 1024, 768, 1024][id])).unwrap();
        assert_eq!(t.performance, cpu_list("1,3").unwrap());
    }
}
