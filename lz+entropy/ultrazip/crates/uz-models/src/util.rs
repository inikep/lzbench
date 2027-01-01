//! Small helpers that the codecs share.

use std::fmt::Display;
use std::io;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use uz_kernels::{Error, Result};

// ---- Bit histories ---------------------------------------------------------------------------
//
// Ported to Rust from Matt Mahoney's ZPAQ (`libzpaq.cpp`, Public Domain): the 256-state machine whose
// states are how many zeros and ones a context has seen, and which came last.

/// How many states stand for `n0` zeros and `n1` ones: 0 when the machine cannot tell them from smaller
/// counts, 2 when it also knows the last bit.
pub(crate) fn num_states(n0: i32, n1: i32) -> i32 {
    const BOUND: [i32; 6] = [20, 48, 15, 8, 6, 5];
    if n0 < n1 {
        return num_states(n1, n0);
    }
    if n0 < 0 || !(0..6).contains(&n1) || n0 > BOUND[n1 as usize] {
        return 0;
    }
    1 + i32::from(n1 > 0 && n0 + n1 <= 17)
}

/// Forgets part of the count `n` when the other bit comes.
pub(crate) fn discount(n: &mut i32) {
    let v = *n;
    *n = i32::from(v >= 1)
        + i32::from(v >= 2)
        + i32::from(v >= 3)
        + i32::from(v >= 4)
        + i32::from(v >= 5)
        + i32::from(v >= 7)
        + i32::from(v >= 8);
}

/// Takes the counts to those of the nearest state after bit `y`.
pub(crate) fn next_state(n0: &mut i32, n1: &mut i32, y: i32) {
    if *n0 < *n1 {
        next_state(n1, n0, 1 - y);
        return;
    }
    if y != 0 {
        *n1 += 1;
        discount(n0);
    } else {
        *n0 += 1;
        discount(n1);
    }
    while num_states(*n0, *n1) == 0 {
        if *n1 < 2 {
            *n0 -= 1;
        } else {
            *n0 = (*n0 * (*n1 - 1) + (*n1 / 2)) / *n1;
            *n1 -= 1;
        }
    }
}

// ---- Memory ----------------------------------------------------------------------------------

/// Asks for the cache line of `p` ahead of its use. Any address will do, null and dangling ones
/// included: nothing is read. Does nothing on other machines than x86-64.
#[inline(always)]
pub(crate) fn prefetch_t0(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a hint that never faults, whatever the address, and SSE is part of
    // every x86-64 machine.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast::<i8>());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// `len` zero bytes, or `CorruptStream(msg)` when there is no room for them: a decoder that takes `len`
/// from its input must not abort the program. Safe code throughout: `resize` writes the zeros.
pub(crate) fn try_alloc_zeroed(len: usize, msg: &'static str) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::CorruptStream(msg.into()))?;
    v.resize(len, 0);
    Ok(v)
}

// ---- Errors and locks ------------------------------------------------------------------------

/// `e` with what was being done in front of it. Keeps its kind.
#[cold]
pub(crate) fn io_err(ctx: impl Display, e: io::Error) -> Error {
    Error::Io(io::Error::new(e.kind(), format!("{ctx}: {e}")))
}

/// Locks `m`, even after a thread panicked with it.
///
/// For state that no panic leaves half-updated, in threads of a `std::thread::scope`: the scope raises
/// the panic again once all have ended (`crate::EndOnPanic` sees to that), so no result built on that
/// state gets out.
#[inline]
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Condvar::wait` that goes on after a panic, as [`lock`] does.
#[inline]
pub(crate) fn wait<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

// ---- Little-endian numbers -------------------------------------------------------------------

/// The `u32` at the start of `p`.
///
/// # Panics
/// When `p` is shorter than 4 bytes.
#[inline(always)]
pub(crate) fn get_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

/// The `u64` at the start of `p`.
///
/// # Panics
/// When `p` is shorter than 8 bytes.
#[inline(always)]
pub(crate) fn get_u64(p: &[u8]) -> u64 {
    u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]])
}

/// Appends `x` to `v`.
#[inline(always)]
pub(crate) fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// Appends `x` to `v`.
#[inline(always)]
pub(crate) fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

// ---- Fixed-point logistic tables (shared by `cc` and `cm`) -----------------------------------
//
// Logistic squash/stretch convention inspired by Matt Mahoney's ZPAQ (Public Domain);
// 129-knot SQ table independently computed.

#[cfg(any(feature = "cc", feature = "cm"))]
const LOGISTIC_SQ: [u16; 129] = [
    22, 25, 28, 32, 36, 41, 47, 53, 60, 68, 77, 87, 98, 111, 126, 143, 162, 184, 208, 236, 267,
    302, 342, 387, 439, 497, 562, 636, 720, 815, 922, 1042, 1179, 1333, 1506, 1701, 1921, 2168,
    2446, 2758, 3108, 3500, 3938, 4427, 4971, 5577, 6249, 6992, 7812, 8714, 9702, 10782, 11955,
    13226, 14595, 16062, 17625, 19282, 21025, 22849, 24743, 26695, 28693, 30723, 32768, 34813,
    36843, 38841, 40793, 42687, 44511, 46254, 47911, 49474, 50941, 52310, 53581, 54754, 55834,
    56822, 57724, 58544, 59287, 59959, 60565, 61109, 61598, 62036, 62428, 62778, 63090, 63368,
    63615, 63835, 64030, 64203, 64357, 64494, 64614, 64721, 64816, 64900, 64974, 65039, 65097,
    65149, 65194, 65234, 65269, 65300, 65328, 65352, 65374, 65393, 65410, 65425, 65438, 65449,
    65459, 65468, 65476, 65483, 65489, 65495, 65500, 65504, 65508, 65511, 65514,
];

#[cfg(any(feature = "cc", feature = "cm"))]
const fn build_squash16() -> [u16; 4096] {
    let mut t = [0u16; 4096];
    let mut x = 0usize;
    while x < 4096 {
        let i = x >> 5;
        let w = (x & 31) as u32;
        t[x] = ((LOGISTIC_SQ[i] as u32 * (32 - w) + LOGISTIC_SQ[i + 1] as u32 * w + 16) >> 5)
            as u16;
        x += 1;
    }
    t
}

#[cfg(any(feature = "cc", feature = "cm"))]
const fn build_stretch(sq: &[u16; 4096]) -> [i16; 4096] {
    let mut t = [0i16; 4096];
    let mut pi = 0usize;
    let mut d = -2047i32;
    while d <= 2047 {
        let v = (sq[(d + 2048) as usize] >> 4) as usize;
        let mut i = pi;
        while i <= v {
            t[i] = d as i16;
            i += 1;
        }
        pi = v + 1;
        d += 1;
    }
    let mut i = pi;
    while i < 4096 {
        t[i] = 2047;
        i += 1;
    }
    t
}

#[cfg(any(feature = "cc", feature = "cm"))]
pub(crate) static SQUASH16_T: [u16; 4096] = build_squash16();

#[cfg(any(feature = "cc", feature = "cm"))]
pub(crate) static STRETCH_T: [i16; 4096] = build_stretch(&SQUASH16_T);

#[cfg(test)]
mod tests {
    use super::*;

    /// The table that the codecs build from the three functions: `[next on 0, next on 1, zeros, ones]`.
    fn state_table() -> [[u8; 4]; 256] {
        let mut ids = [[[0u8; 2]; 50]; 50];
        let mut state = 0;
        for total in 0..50 {
            for n1 in 0..=total {
                let n0 = total - n1;
                let n = num_states(n0, n1);
                if n != 0 {
                    ids[n0 as usize][n1 as usize] = [state as u8, (state + n - 1) as u8];
                    state += n;
                }
            }
        }
        let mut table = [[0u8; 4]; 256];
        for n0 in 0..50 {
            for n1 in 0..50 {
                for y in 0..num_states(n0, n1) {
                    let next = |bit: i32| {
                        let (mut a, mut b) = (n0, n1);
                        next_state(&mut a, &mut b, bit);
                        ids[a as usize][b as usize][bit as usize]
                    };
                    let id = ids[n0 as usize][n1 as usize][y as usize];
                    table[usize::from(id)] = [next(0), next(1), n0 as u8, n1 as u8];
                }
            }
        }
        table
    }

    /// Archives depend on every entry.
    #[test]
    fn the_state_table_never_changes() {
        let table = state_table();
        assert_eq!((table[0], table[1], table[255]), ([1, 2, 0, 0], [3, 5, 1, 0], [0; 4]));
        assert_eq!(uz_kernels::crc32::crc32(table.as_flattened()), 0x77a1_e24c);
        // Counts out of range have no state.
        for (n0, n1) in [(-1, 0), (0, -1), (21, 0), (0, 21), (49, 1), (6, 6), (i32::MAX, 0)] {
            assert_eq!(num_states(n0, n1), 0, "{n0} zeros, {n1} ones");
        }
    }

    #[test]
    fn a_prefetch_reads_nothing() {
        let byte = 7u8;
        for p in [std::ptr::null(), std::ptr::without_provenance(usize::MAX), &raw const byte] {
            prefetch_t0(p);
        }
    }

    #[test]
    fn an_allocation_that_fails_is_an_error() {
        assert_eq!(try_alloc_zeroed(0, "none").unwrap(), []);
        let zeros = try_alloc_zeroed(1000, "none").unwrap();
        assert_eq!((zeros.capacity(), &zeros[..]), (1000, &[0u8; 1000][..]));
        for len in [usize::MAX, isize::MAX as usize] {
            assert!(
                matches!(try_alloc_zeroed(len, "too long"), Err(Error::CorruptStream(m)) if m == "too long")
            );
        }
    }

    #[test]
    fn an_io_error_keeps_its_kind_and_says_where() {
        let e =
            io_err(format_args!("open {}", "a.uz"), io::Error::new(io::ErrorKind::NotFound, "no such file"));
        let Error::Io(e) = e else { panic!("{e}") };
        assert_eq!((e.kind(), e.to_string()), (io::ErrorKind::NotFound, "open a.uz: no such file".into()));
    }

    #[test]
    fn a_poisoned_lock_still_opens() {
        let (state, changed) = (Mutex::new(0), Condvar::new());
        std::thread::scope(|s| {
            // The worker only gets the lock once this thread waits.
            let mut n = lock(&state);
            let worker = s.spawn(|| {
                let mut n = lock(&state);
                *n = 1;
                changed.notify_all();
                panic!("a worker fails with the lock held");
            });
            while *n == 0 {
                n = wait(&changed, n);
            }
            drop(n);
            assert!(worker.join().is_err());
        });
        assert!(state.is_poisoned());
        assert_eq!(*lock(&state), 1);
    }

    #[test]
    fn numbers_are_little_endian() {
        let mut v = vec![0xFF];
        put_u32(&mut v, 0x0403_0201);
        put_u64(&mut v, 0x0C0B_0A09_0807_0605);
        assert_eq!(v, [0xFF, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!((get_u32(&v[1..]), get_u64(&v[5..])), (0x0403_0201, 0x0C0B_0A09_0807_0605));
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn a_short_number_panics() {
        get_u64(&[0; 7]);
    }
}
