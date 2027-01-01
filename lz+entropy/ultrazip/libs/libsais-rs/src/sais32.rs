//! In-place 32-bit SA-IS recursion: single-threaded port of `libsais_main_32s_recursion`
//! from Ilya Grebnov's `libsais` 2.12.3 (`6k` / `4k` / `2k` / `1k` bucket layouts, sign-bit
//! distinct LMS naming, and compaction of unique LMS suffixes before recursing).
//!
//! Exactly as in C, the reduced string `T` of each recursion level lives *inside* the parent's
//! suffix-array buffer, and bucket arrays are carved out of its free space. All routines here
//! therefore operate on raw pointers into a single allocation; every `unsafe fn` documents the
//! extent it requires.

use std::sync::atomic::{AtomicIsize, Ordering};

use crate::sais::{prefetch_r, prefetch_w};
use crate::team::{SPtr, Team, block_range};

const SAINT_MAX: i32 = i32::MAX;
const SAINT_MIN: i32 = i32::MIN;
const SUFFIX_GROUP_BIT: u32 = 31;
const SUFFIX_GROUP_MARKER: i32 = 1 << (SUFFIX_GROUP_BIT - 1);
const LOCAL_BUFFER_SIZE: isize = 2000;
const PD: isize = 64;
const PLACE_CHUNK: isize = 16;

/// Lossless widening of the index types mixed by the C code into `isize` pointer offsets.
trait Ix: Copy {
    fn ix(self) -> isize;
}

impl Ix for isize {
    #[inline(always)]
    fn ix(self) -> isize {
        self
    }
}

impl Ix for i32 {
    #[inline(always)]
    fn ix(self) -> isize {
        self as isize
    }
}

impl Ix for u32 {
    #[inline(always)]
    fn ix(self) -> isize {
        self as isize
    }
}

/// `*p.offset(i)` place expression (must be used inside an `unsafe` block).
macro_rules! at {
    ($p:expr, $i:expr) => {
        *$p.offset(Ix::ix($i))
    };
}

/// Read prefetch of `p + i` (address computed with wrapping arithmetic: never dereferenced).
macro_rules! pfr {
    ($p:expr, $i:expr) => {
        prefetch_r($p.wrapping_offset(Ix::ix($i)))
    };
}

/// Write prefetch of `p + i` (address computed with wrapping arithmetic: never dereferenced).
macro_rules! pfw {
    ($p:expr, $i:expr) => {
        prefetch_w($p.wrapping_offset(Ix::ix($i)))
    };
}

mod par;
pub(crate) use par::Par32;

/// Optional thread team for the block-parallel scans (`None`: the single-threaded code path).
type ParRef<'p> = Option<&'p Par32<'p, 'p>>;

/// The resolver team of `par` (`None` without a team).
fn par_resolve<'a>(par: ParRef<'a>) -> Option<ResolveTeam<'a, 'a>> {
    par.map(|p| ResolveTeam { team: p.team(), scale: p.scale() })
}

#[inline(always)]
fn b2<C: Ix, S: Ix>(c: C, s: S) -> isize {
    (c.ix() << 1) + s.ix()
}

#[inline(always)]
fn b4<C: Ix, S: Ix>(c: C, s: S) -> isize {
    (c.ix() << 2) + s.ix()
}

#[inline(always)]
fn sbit(b: bool) -> i32 {
    i32::from(b) << 31
}

#[inline(always)]
fn gbit(b: bool) -> i32 {
    i32::from(b) << (SUFFIX_GROUP_BIT - 1)
}

/// Rounds `p` up to the next `align_elems * 4`-byte boundary.
#[inline(always)]
fn align_up(p: *mut i32, align_elems: isize) -> *mut i32 {
    let bytes = (align_elems as usize) * 4;
    let addr = p as usize;
    let aligned = (addr + bytes - 1) & !(bytes - 1);
    p.wrapping_add((aligned - addr) / 4)
}

#[inline(always)]
unsafe fn zero(p: *mut i32, count: isize) {
    if count > 0 {
        // SAFETY: caller guarantees `p[0..count]` is writable.
        unsafe { p.write_bytes(0, count as usize) };
    }
}

#[inline(always)]
unsafe fn mmove(dst: *mut i32, src: *const i32, count: isize) {
    if count > 0 {
        // SAFETY: caller guarantees both ranges are valid; `copy` tolerates overlap.
        unsafe { std::ptr::copy(src, dst, count as usize) };
    }
}

// ============================================================================
// LMS counting / gathering
// ============================================================================

/// # Safety
/// `t[0..n]`, `sa[0..n]` and `buckets[0..4k]` valid; `t` values in `0..k`; `n >= 2`.
unsafe fn count_and_gather_lms_suffixes_32s_4k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 4 * k);
        let mut m = n - 1;
        let mut c0 = at!(t, m) as isize;
        let mut c1: isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut i = m - 1;
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, b4(at!(t, i - PD), 0));
            pfw!(buckets, b4(at!(t, i - PD - 1), 0));
            pfw!(buckets, b4(at!(t, i - PD - 2), 0));
            pfw!(buckets, b4(at!(t, i - PD - 3), 0));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i + 1) as i32;
            m -= f1 & !f0;
            at!(buckets, b4(c0, f0 + f0 + f1)) += 1;

            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = i as i32;
            m -= f0 & !f1;
            at!(buckets, b4(c1, f1 + f1 + f0)) += 1;

            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i - 1) as i32;
            m -= f1 & !f0;
            at!(buckets, b4(c0, f0 + f0 + f1)) += 1;

            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i - 2) as i32;
            m -= f0 & !f1;
            at!(buckets, b4(c1, f1 + f1 + f0)) += 1;

            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i + 1) as i32;
            m -= f0 & !f1;
            at!(buckets, b4(c1, f1 + f1 + f0)) += 1;
            i -= 1;
        }
        // Virtual sentinel `c1 = -1` before position 0 => `f1 = 0`.
        at!(sa, m) = 0;
        at!(buckets, b4(c0, f0 + f0)) += 1;
        n - 1 - m
    }
}

/// [`count_and_gather_lms_suffixes_32s_4k`], split over two threads of `par`'s team when there is
/// one. The LMS suffixes are gathered into `sa[n - m .. n]`; only the split leaves `sa[n - m - 1]`
/// unwritten (the caller clears `sa[0 .. n - m]` either way).
///
/// # Safety
/// As [`count_and_gather_lms_suffixes_32s_4k`]; `buckets` and `t` do not overlap `sa[0..n]`.
unsafe fn count_and_gather_32s_4k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
    par: ParRef<'_>,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        match par {
            Some(p) => p.count_and_gather_4k(t, sa, n, k, buckets),
            None => count_and_gather_lms_suffixes_32s_4k(t, sa, n, k, buckets),
        }
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]` and `buckets[0..2k]` valid; `t` values in `0..k`; `n >= 2`.
unsafe fn count_and_gather_lms_suffixes_32s_2k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 2 * k);
        let mut m = n - 1;
        let mut c0 = at!(t, m) as isize;
        let mut c1: isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut i = m - 1;
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, b2(at!(t, i - PD), 0));
            pfw!(buckets, b2(at!(t, i - PD - 1), 0));
            pfw!(buckets, b2(at!(t, i - PD - 2), 0));
            pfw!(buckets, b2(at!(t, i - PD - 3), 0));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i + 1) as i32;
            m -= f1 & !f0;
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = i as i32;
            m -= f0 & !f1;
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i - 1) as i32;
            m -= f1 & !f0;
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i - 2) as i32;
            m -= f0 & !f1;
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i + 1) as i32;
            m -= f0 & !f1;
            at!(buckets, b2(c1, f0 & !f1)) += 1;
            i -= 1;
        }
        at!(sa, m) = 0;
        at!(buckets, b2(c0, 0)) += 1;
        n - 1 - m
    }
}

/// Same as [`count_and_gather_lms_suffixes_32s_2k`] but skips (does not gather) LMS suffixes
/// whose symbol carries the `SAINT_MIN` "removed unique" mark; bucket counts use unmarked symbols.
///
/// # Safety
/// `t[0..n]`, `sa[0..n]` and `buckets[0..2k]` valid; `t & SAINT_MAX` in `0..k`; `n >= 2`.
unsafe fn count_and_gather_compacted_lms_suffixes_32s_2k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
) -> isize {
    const MX: isize = SAINT_MAX as isize;
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 2 * k);
        let mut m = n - 1;
        let mut c0 = at!(t, m) as isize;
        let mut c1: isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut i = m - 1;
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, b2(at!(t, i - PD) & SAINT_MAX, 0));
            pfw!(buckets, b2(at!(t, i - PD - 1) & SAINT_MAX, 0));
            pfw!(buckets, b2(at!(t, i - PD - 2) & SAINT_MAX, 0));
            pfw!(buckets, b2(at!(t, i - PD - 3) & SAINT_MAX, 0));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i + 1) as i32;
            m -= f1 & !f0 & isize::from(c0 >= 0);
            c0 &= MX;
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = i as i32;
            m -= f0 & !f1 & isize::from(c1 >= 0);
            c1 &= MX;
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i - 1) as i32;
            m -= f1 & !f0 & isize::from(c0 >= 0);
            c0 &= MX;
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i - 2) as i32;
            m -= f0 & !f1 & isize::from(c1 >= 0);
            c1 &= MX;
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i + 1) as i32;
            m -= f0 & !f1 & isize::from(c1 >= 0);
            c1 &= MX;
            at!(buckets, b2(c1, f0 & !f1)) += 1;
            i -= 1;
        }
        c1 = -1;
        f1 = isize::from(c1 > c0 - f0);
        at!(sa, m) = 0;
        m -= f1 & !f0 & isize::from(c0 >= 0);
        c0 &= MX;
        at!(buckets, b2(c0, f1 & !f0)) += 1;
        n - 1 - m
    }
}

/// # Safety
/// `t[0..n]` and `buckets[0..2k]` valid; `t` values in `0..k`; `n >= 2`.
unsafe fn count_lms_suffixes_32s_2k(t: *const i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 2 * k);
        let mut c0 = at!(t, n - 1) as isize;
        let mut c1: isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut i = n - 2;
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, b2(at!(t, i - PD), 0));
            pfw!(buckets, b2(at!(t, i - PD - 1), 0));
            pfw!(buckets, b2(at!(t, i - PD - 2), 0));
            pfw!(buckets, b2(at!(t, i - PD - 3), 0));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b2(c1, f0 & !f1)) += 1;
            i -= 1;
        }
        at!(buckets, b2(c0, 0)) += 1;
    }
}

/// The bucket counts of [`count_and_gather_lms_suffixes_32s_4k`] without the gather (C
/// `libsais_count_lms_suffixes_32s_4k`); the parallel split runs it beside
/// [`gather_lms_suffixes_32s`].
///
/// # Safety
/// `t[0..n]` and `buckets[0..4k]` valid; `t` values in `0..k`; `n >= 2`.
unsafe fn count_lms_suffixes_32s_4k(t: *const i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 4 * k);
        let mut c0 = at!(t, n - 1) as isize;
        let mut c1: isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut i = n - 2;
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, b4(at!(t, i - PD), 0));
            pfw!(buckets, b4(at!(t, i - PD - 1), 0));
            pfw!(buckets, b4(at!(t, i - PD - 2), 0));
            pfw!(buckets, b4(at!(t, i - PD - 3), 0));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(buckets, b4(c0, f0 + f0 + f1)) += 1;

            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b4(c1, f1 + f1 + f0)) += 1;

            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(buckets, b4(c0, f0 + f0 + f1)) += 1;

            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b4(c1, f1 + f1 + f0)) += 1;

            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b4(c1, f1 + f1 + f0)) += 1;
            i -= 1;
        }
        at!(buckets, b4(c0, f0 + f0)) += 1;
    }
}

/// The bucket counts of [`count_and_gather_compacted_lms_suffixes_32s_2k`] without the gather
/// (C `libsais_count_compacted_lms_suffixes_32s_2k`); the parallel split runs it beside
/// [`gather_compacted_lms_suffixes_32s`].
///
/// # Safety
/// `t[0..n]` and `buckets[0..2k]` valid; `t & SAINT_MAX` in `0..k`; `n >= 2`.
unsafe fn count_compacted_lms_suffixes_32s_2k(t: *const i32, n: isize, k: isize, buckets: *mut i32) {
    const MX: isize = SAINT_MAX as isize;
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 2 * k);
        let mut c0 = at!(t, n - 1) as isize;
        let mut c1: isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut i = n - 2;
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, b2(at!(t, i - PD) & SAINT_MAX, 0));
            pfw!(buckets, b2(at!(t, i - PD - 1) & SAINT_MAX, 0));
            pfw!(buckets, b2(at!(t, i - PD - 2) & SAINT_MAX, 0));
            pfw!(buckets, b2(at!(t, i - PD - 3) & SAINT_MAX, 0));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            c0 &= MX;
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            c1 &= MX;
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            c0 &= MX;
            at!(buckets, b2(c0, f1 & !f0)) += 1;

            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            c1 &= MX;
            at!(buckets, b2(c1, f0 & !f1)) += 1;

            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            c1 &= MX;
            at!(buckets, b2(c1, f0 & !f1)) += 1;
            i -= 1;
        }
        c1 = -1;
        f1 = isize::from(c1 > c0 - f0);
        c0 &= MX;
        at!(buckets, b2(c0, f1 & !f0)) += 1;
    }
}

/// Gathers all LMS positions (text order) into `sa[n - m .. n]`, returning `m`.
///
/// # Safety
/// `t[0..n]` and `sa[0..n]` valid; `n >= 2`.
unsafe fn gather_lms_suffixes_32s(t: *const i32, sa: *mut i32, n: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut i = n - 2;
        let mut m = n - 1;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut c0 = at!(t, n - 1) as isize;
        let mut c1: isize;
        while i >= 3 {
            pfr!(t, i - PD);
            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i + 1) as i32;
            m -= f1 & !f0;
            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = i as i32;
            m -= f0 & !f1;
            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i - 1) as i32;
            m -= f1 & !f0;
            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i - 2) as i32;
            m -= f0 & !f1;
            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i + 1) as i32;
            m -= f0 & !f1;
            i -= 1;
        }
        n - 1 - m
    }
}

/// Gathers LMS positions whose symbol is not marked as a removed unique suffix.
///
/// # Safety
/// `t[0..n]` and `sa[0..n]` valid; `n >= 2`.
unsafe fn gather_compacted_lms_suffixes_32s(t: *const i32, sa: *mut i32, n: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut i = n - 2;
        let mut m = n - 1;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut c0 = at!(t, n - 1) as isize;
        let mut c1: isize;
        while i >= 3 {
            pfr!(t, i - PD);
            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i + 1) as i32;
            m -= f1 & !f0 & isize::from(c0 >= 0);
            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = i as i32;
            m -= f0 & !f1 & isize::from(c1 >= 0);
            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            at!(sa, m) = (i - 1) as i32;
            m -= f1 & !f0 & isize::from(c0 >= 0);
            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i - 2) as i32;
            m -= f0 & !f1 & isize::from(c1 >= 0);
            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(sa, m) = (i + 1) as i32;
            m -= f0 & !f1 & isize::from(c1 >= 0);
            i -= 1;
        }
        n - 1 - m
    }
}

/// # Safety
/// `t[0..n]` and `buckets[0..k]` valid; `t` values in `0..k`.
unsafe fn count_suffixes_32s(t: *const i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, k);
        let mut i = 0isize;
        while i < n - 7 {
            pfr!(t, i + PD);
            for x in 0..8 {
                at!(buckets, at!(t, i + x)) += 1;
            }
            i += 8;
        }
        while i < n {
            at!(buckets, at!(t, i)) += 1;
            i += 1;
        }
    }
}

// ============================================================================
// Bucket initialization
// ============================================================================

/// # Safety
/// `buckets[0..6k]` valid.
unsafe fn initialize_buckets_start_and_end_32s_6k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        let start = buckets.offset(4 * k);
        let end = buckets.offset(5 * k);
        let mut sum = 0i32;
        for j in 0..k {
            let i = b4(j, 0);
            at!(start, j) = sum;
            sum += at!(buckets, i) + at!(buckets, i + 1) + at!(buckets, i + 2) + at!(buckets, i + 3);
            at!(end, j) = sum;
        }
    }
}

/// # Safety
/// `buckets[0..4k]` valid.
unsafe fn initialize_buckets_start_and_end_32s_4k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        let start = buckets.offset(2 * k);
        let end = buckets.offset(3 * k);
        let mut sum = 0i32;
        for j in 0..k {
            let i = b2(j, 0);
            at!(start, j) = sum;
            sum += at!(buckets, i) + at!(buckets, i + 1);
            at!(end, j) = sum;
        }
    }
}

/// # Safety
/// `buckets[0..2k]` valid.
unsafe fn initialize_buckets_end_32s_2k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        let mut sum0 = 0i32;
        for j in 0..k {
            let i = b2(j, 0);
            sum0 += at!(buckets, i) + at!(buckets, i + 1);
            at!(buckets, i) = sum0;
        }
    }
}

/// # Safety
/// `buckets[0..2k]` valid; `k >= 1`.
unsafe fn initialize_buckets_start_and_end_32s_2k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        for j in 0..k {
            at!(buckets, j) = at!(buckets, b2(j, 0));
        }
        at!(buckets, k) = 0;
        mmove(buckets.offset(k + 1), buckets, k - 1);
    }
}

/// # Safety
/// `buckets[0..k]` valid.
unsafe fn initialize_buckets_start_32s_1k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        let mut sum = 0i32;
        for i in 0..k {
            let tmp = at!(buckets, i);
            at!(buckets, i) = sum;
            sum += tmp;
        }
    }
}

/// # Safety
/// `buckets[0..k]` valid.
unsafe fn initialize_buckets_end_32s_1k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        let mut sum = 0i32;
        for i in 0..k {
            sum += at!(buckets, i);
            at!(buckets, i) = sum;
        }
    }
}

/// # Safety
/// `t[0..=first_lms_suffix]` and `buckets[0..2k]` valid.
unsafe fn initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(
    t: *const i32,
    k: isize,
    buckets: *mut i32,
    first_lms_suffix: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let c = at!(t, first_lms_suffix);
        at!(buckets, b2(c, 0)) += 1;
        at!(buckets, b2(c, 1)) -= 1;
        let (mut sum0, mut sum1) = (0i32, 0i32);
        for j in 0..k {
            let i = b2(j, 0);
            sum0 += at!(buckets, i) + at!(buckets, i + 1);
            sum1 += at!(buckets, i + 1);
            at!(buckets, i) = sum0;
            at!(buckets, i + 1) = sum1;
        }
    }
}

/// # Safety
/// `t[0..=first_lms_suffix]` and `buckets[0..6k]` valid.
unsafe fn initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(
    t: *const i32,
    k: isize,
    buckets: *mut i32,
    mut first_lms_suffix: isize,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut f0: isize = 0;
        let mut f1: isize;
        let mut c0 = at!(t, first_lms_suffix) as isize;
        let mut c1: isize;
        while first_lms_suffix > 0 {
            first_lms_suffix -= 1;
            c1 = c0;
            c0 = at!(t, first_lms_suffix) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            at!(buckets, b4(c1, f1 + f1 + f0)) -= 1;
        }
        at!(buckets, b4(c0, f0 + f0)) -= 1;

        let temp = buckets.offset(4 * k);
        let mut sum = 0i32;
        for j in 0..k {
            let i = b4(j, 0);
            sum += at!(buckets, i + 1) + at!(buckets, i + 3);
            at!(temp, j) = sum;
        }
        sum as isize
    }
}

/// # Safety
/// `t[0..=first_lms_suffix]` and `buckets[0..4k]` valid.
unsafe fn initialize_buckets_for_radix_and_partial_sorting_32s_4k(
    t: *const i32,
    k: isize,
    buckets: *mut i32,
    first_lms_suffix: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let start = buckets.offset(2 * k);
        let end = buckets.offset(3 * k);
        let c = at!(t, first_lms_suffix);
        at!(buckets, b2(c, 0)) += 1;
        at!(buckets, b2(c, 1)) -= 1;
        let (mut sum0, mut sum1) = (0i32, 0i32);
        for j in 0..k {
            let i = b2(j, 0);
            at!(start, j) = sum1;
            sum0 += at!(buckets, i + 1);
            sum1 += at!(buckets, i) + at!(buckets, i + 1);
            at!(buckets, i + 1) = sum0;
            at!(end, j) = sum1;
        }
    }
}

/// # Safety
/// `t[0..=first_lms_suffix]` and `buckets[0..6k]` valid.
unsafe fn initialize_buckets_for_partial_sorting_32s_6k(
    t: *const i32,
    k: isize,
    buckets: *mut i32,
    first_lms_suffix: isize,
    left_suffixes_count: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let temp = buckets.offset(4 * k);
        let mut sum0 = (left_suffixes_count + 1) as i32;
        let mut sum1 = 0i32;
        let mut sum2 = 0i32;
        let first_sym = at!(t, first_lms_suffix) as isize;
        let mut c = 0isize;
        let mut step = |c: isize, sum1: i32| {
            let i = b4(c, 0);
            let j = b2(c, 0);
            let ss = at!(buckets, i);
            let ls = at!(buckets, i + 1);
            let sl = at!(buckets, i + 2);
            let ll = at!(buckets, i + 3);
            at!(buckets, i) = sum0;
            at!(buckets, i + 1) = sum2;
            at!(buckets, i + 2) = 0;
            at!(buckets, i + 3) = 0;
            sum0 += ss + sl;
            let sum1 = sum1 + ls;
            sum2 += ls + ll;
            at!(temp, j) = sum0;
            at!(temp, j + 1) = sum1;
            sum1
        };
        while c != first_sym {
            sum1 = step(c, sum1);
            c += 1;
        }
        sum1 += 1;
        while c < k {
            sum1 = step(c, sum1);
            c += 1;
        }
    }
}

// ============================================================================
// LMS radix sort
// ============================================================================

/// # Safety
/// `sa[start..start + size]` holds positions into `t`; `induction_bucket[0..k]` valid.
unsafe fn radix_sort_lms_suffixes_32s_6k(
    t: *const i32,
    sa: *mut i32,
    induction_bucket: *mut i32,
    start: isize,
    size: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        let mut i = start + size - 1;
        while i >= start + 2 * PD + 3 {
            pfr!(sa, i - 3 * PD);
            pfr!(t, at!(sa, i - 2 * PD));
            pfr!(t, at!(sa, i - 2 * PD - 1));
            pfr!(t, at!(sa, i - 2 * PD - 2));
            pfr!(t, at!(sa, i - 2 * PD - 3));
            pfw!(ib, at!(t, at!(sa, i - PD)));
            pfw!(ib, at!(t, at!(sa, i - PD - 1)));
            pfw!(ib, at!(t, at!(sa, i - PD - 2)));
            pfw!(ib, at!(t, at!(sa, i - PD - 3)));
            for x in 0..4 {
                let p = at!(sa, i - x);
                let b = ib.offset(at!(t, p).ix());
                *b -= 1;
                at!(sa, *b) = p;
            }
            i -= 4;
        }
        while i >= start {
            let p = at!(sa, i);
            let b = ib.offset(at!(t, p).ix());
            *b -= 1;
            at!(sa, *b) = p;
            i -= 1;
        }
    }
}

/// # Safety
/// `sa[start..start + size]` holds positions into `t`; `induction_bucket[0..2k - 1]` valid.
unsafe fn radix_sort_lms_suffixes_32s_2k(
    t: *const i32,
    sa: *mut i32,
    induction_bucket: *mut i32,
    start: isize,
    size: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        let mut i = start + size - 1;
        while i >= start + 2 * PD + 3 {
            pfr!(sa, i - 3 * PD);
            pfr!(t, at!(sa, i - 2 * PD));
            pfr!(t, at!(sa, i - 2 * PD - 1));
            pfr!(t, at!(sa, i - 2 * PD - 2));
            pfr!(t, at!(sa, i - 2 * PD - 3));
            pfw!(ib, b2(at!(t, at!(sa, i - PD)), 0));
            pfw!(ib, b2(at!(t, at!(sa, i - PD - 1)), 0));
            pfw!(ib, b2(at!(t, at!(sa, i - PD - 2)), 0));
            pfw!(ib, b2(at!(t, at!(sa, i - PD - 3)), 0));
            for x in 0..4 {
                let p = at!(sa, i - x);
                let b = ib.offset(b2(at!(t, p), 0));
                *b -= 1;
                at!(sa, *b) = p;
            }
            i -= 4;
        }
        while i >= start {
            let p = at!(sa, i);
            let b = ib.offset(b2(at!(t, p), 0));
            *b -= 1;
            at!(sa, *b) = p;
            i -= 1;
        }
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]` and `buckets[0..k]` (bucket ends) valid; `n >= 2`.
unsafe fn radix_sort_lms_suffixes_32s_1k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    buckets: *mut i32,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut i = n - 2;
        let mut m = 0isize;
        let mut f0: isize = 1;
        let mut f1: isize;
        let mut c0 = at!(t, n - 1) as isize;
        let mut c1: isize;
        let mut c2: isize = 0;
        macro_rules! put {
            ($c:expr, $pos:expr) => {{
                c2 = $c;
                at!(buckets, c2) -= 1;
                at!(sa, at!(buckets, c2)) = ($pos) as i32;
                m += 1;
            }};
        }
        while i >= PD + 3 {
            pfr!(t, i - 2 * PD);
            pfw!(buckets, at!(t, i - PD));
            pfw!(buckets, at!(t, i - PD - 1));
            pfw!(buckets, at!(t, i - PD - 2));
            pfw!(buckets, at!(t, i - PD - 3));

            c1 = at!(t, i) as isize;
            f1 = isize::from(c1 > c0 - f0);
            if (f1 & !f0) != 0 {
                put!(c0, i + 1);
            }
            c0 = at!(t, i - 1) as isize;
            f0 = isize::from(c0 > c1 - f1);
            if (f0 & !f1) != 0 {
                put!(c1, i);
            }
            c1 = at!(t, i - 2) as isize;
            f1 = isize::from(c1 > c0 - f0);
            if (f1 & !f0) != 0 {
                put!(c0, i - 1);
            }
            c0 = at!(t, i - 3) as isize;
            f0 = isize::from(c0 > c1 - f1);
            if (f0 & !f1) != 0 {
                put!(c1, i - 2);
            }
            i -= 4;
        }
        while i >= 0 {
            c1 = c0;
            c0 = at!(t, i) as isize;
            f1 = f0;
            f0 = isize::from(c0 > c1 - f1);
            if (f0 & !f1) != 0 {
                put!(c1, i + 1);
            }
            i -= 1;
        }
        if m > 1 {
            at!(sa, at!(buckets, c2)) = 0;
        }
        m
    }
}

/// # Safety
/// `induction_bucket[start..start + size]` index valid slots of `sa`.
unsafe fn radix_sort_set_markers_32s_6k(
    sa: *mut i32,
    induction_bucket: *const i32,
    start: isize,
    size: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        let mut i = start;
        while i < start + size - PD - 3 {
            pfr!(ib, i + 2 * PD);
            pfw!(sa, at!(ib, i + PD));
            pfw!(sa, at!(ib, i + PD + 1));
            pfw!(sa, at!(ib, i + PD + 2));
            pfw!(sa, at!(ib, i + PD + 3));
            for x in 0..4 {
                at!(sa, at!(ib, i + x)) |= SAINT_MIN;
            }
            i += 4;
        }
        while i < start + size {
            at!(sa, at!(ib, i)) |= SAINT_MIN;
            i += 1;
        }
    }
}

/// # Safety
/// `induction_bucket[2 * (start..start + size)]` index valid slots of `sa`.
unsafe fn radix_sort_set_markers_32s_4k(
    sa: *mut i32,
    induction_bucket: *const i32,
    start: isize,
    size: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        let mut i = start;
        while i < start + size - PD - 3 {
            pfr!(ib, b2(i + 2 * PD, 0));
            pfw!(sa, at!(ib, b2(i + PD, 0)));
            pfw!(sa, at!(ib, b2(i + PD + 1, 0)));
            pfw!(sa, at!(ib, b2(i + PD + 2, 0)));
            pfw!(sa, at!(ib, b2(i + PD + 3, 0)));
            for x in 0..4 {
                at!(sa, at!(ib, b2(i + x, 0))) |= SUFFIX_GROUP_MARKER;
            }
            i += 4;
        }
        while i < start + size {
            at!(sa, at!(ib, b2(i, 0))) |= SUFFIX_GROUP_MARKER;
            i += 1;
        }
    }
}

// ============================================================================
// Partial (LMS substring) induced sorting
// ============================================================================

/// # Safety
/// Partial-sorting invariants of `libsais` (all scanned entries are suffixes `>= 2`).
unsafe fn partial_sorting_scan_left_to_right_32s_6k(
    t: *const i32,
    sa: *mut i32,
    buckets: *mut i32,
    mut d: i32,
    start: isize,
    size: isize,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let mut i = start;
        while i < start + size - 2 * PD - 1 {
            pfr!(sa, i + 3 * PD);
            let s0 = at!(sa, i + 2 * PD) & SAINT_MAX;
            pfr!(t, s0 - 1);
            pfr!(t, s0 - 2);
            let s1 = at!(sa, i + 2 * PD + 1) & SAINT_MAX;
            pfr!(t, s1 - 1);
            pfr!(t, s1 - 2);
            let p0 = at!(sa, i + PD) & SAINT_MAX;
            pfw!(buckets, b4(at!(t, p0 - i32::from(p0 > 0)), 0));
            let p1 = at!(sa, i + PD + 1) & SAINT_MAX;
            pfw!(buckets, b4(at!(t, p1 - i32::from(p1 > 0)), 0));
            for x in 0..2 {
                let p = at!(sa, i + x);
                d += i32::from(p < 0);
                let q = (p & SAINT_MAX) as isize - 1;
                let tq = at!(t, q);
                let bv = buckets.offset(b4(tq, isize::from(at!(t, q - 1) >= tq)));
                let dst = *bv;
                *bv = dst + 1;
                at!(sa, dst) = (q as i32) | sbit(*bv.add(2) != d);
                *bv.add(2) = d;
            }
            i += 2;
        }
        while i < start + size {
            let p = at!(sa, i);
            d += i32::from(p < 0);
            let q = (p & SAINT_MAX) as isize - 1;
            let tq = at!(t, q);
            let bv = buckets.offset(b4(tq, isize::from(at!(t, q - 1) >= tq)));
            let dst = *bv;
            *bv = dst + 1;
            at!(sa, dst) = (q as i32) | sbit(*bv.add(2) != d);
            *bv.add(2) = d;
            i += 1;
        }
        d
    }
}

/// # Safety
/// Partial-sorting invariants of `libsais`; `buckets[0..4k]` valid.
unsafe fn partial_sorting_scan_left_to_right_32s_4k(
    t: *const i32,
    sa: *mut i32,
    k: isize,
    buckets: *mut i32,
    mut d: i32,
    start: isize,
    size: isize,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let ib = buckets.offset(2 * k);
        let dn = buckets;
        macro_rules! step {
            ($idx:expr) => {{
                let idx = $idx;
                let mut p = at!(sa, idx);
                at!(sa, idx) = p & SAINT_MAX;
                if p > 0 {
                    at!(sa, idx) = 0;
                    d += p >> (SUFFIX_GROUP_BIT - 1);
                    p &= !SUFFIX_GROUP_MARKER;
                    let c = at!(t, p - 1);
                    let lt = at!(t, p - 2) < c;
                    let v = b2(c, isize::from(lt));
                    let dst = at!(ib, c);
                    at!(ib, c) = dst + 1;
                    at!(sa, dst) = (p - 1) | sbit(lt) | gbit(at!(dn, v) != d);
                    at!(dn, v) = d;
                }
            }};
        }
        let mut i = start;
        while i < start + size - 2 * PD - 1 {
            pfw!(sa, i + 3 * PD);
            for x in 0..2 {
                let s = at!(sa, i + 2 * PD + x);
                let ts = if s > 0 { s & !SUFFIX_GROUP_MARKER } else { 2 };
                pfr!(t, ts - 1);
                pfr!(t, ts - 2);
            }
            for x in 0..2 {
                let s = at!(sa, i + PD + x);
                if s > 0 {
                    let ts = at!(t, (s & !SUFFIX_GROUP_MARKER) - 1);
                    pfw!(ib, ts);
                    pfw!(dn, b2(ts, 0));
                }
            }
            step!(i);
            step!(i + 1);
            i += 2;
        }
        while i < start + size {
            step!(i);
            i += 1;
        }
        d
    }
}

/// # Safety
/// Partial-sorting invariants of `libsais`; `induction_bucket[0..k]` valid.
unsafe fn partial_sorting_scan_left_to_right_32s_1k(
    t: *const i32,
    sa: *mut i32,
    induction_bucket: *mut i32,
    start: isize,
    size: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        macro_rules! step {
            ($idx:expr) => {{
                let idx = $idx;
                let p = at!(sa, idx);
                if p > 0 {
                    at!(sa, idx) = 0;
                    let c = at!(t, p - 1);
                    let dst = at!(ib, c);
                    at!(ib, c) = dst + 1;
                    at!(sa, dst) = (p - 1) | sbit(at!(t, p - 2) < c);
                } else {
                    at!(sa, idx) = p & SAINT_MAX;
                }
            }};
        }
        let mut i = start;
        while i < start + size - 2 * PD - 1 {
            pfw!(sa, i + 3 * PD);
            for x in 0..2 {
                let s = at!(sa, i + 2 * PD + x);
                let ts = if s > 0 { s } else { 1 };
                pfr!(t, ts - 1);
            }
            for x in 0..2 {
                let s = at!(sa, i + PD + x);
                let ts = if s > 0 { s } else { 2 };
                pfw!(ib, at!(t, ts - 1));
                pfr!(t, ts - 2);
            }
            step!(i);
            step!(i + 1);
            i += 2;
        }
        while i < start + size {
            step!(i);
            i += 1;
        }
    }
}

/// # Safety
/// `sa[0..n]` and `buckets[0..6k]` valid; `n >= 2`.
unsafe fn partial_sorting_scan_left_to_right_32s_6k_omp(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    buckets: *mut i32,
    left_suffixes_count: isize,
    mut d: i32,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let v = b4(at!(t, n - 1), isize::from(at!(t, n - 2) >= at!(t, n - 1)));
        let dst = at!(buckets, v);
        at!(buckets, v) = dst + 1;
        at!(sa, dst) = ((n - 1) as i32) | SAINT_MIN;
        d += 1;
        at!(buckets, 2 + v) = d;
        partial_sorting_scan_left_to_right_32s_6k(t, sa, buckets, d, 0, left_suffixes_count)
    }
}

/// # Safety
/// `sa[0..n]` and `buckets[0..4k]` valid; `n >= 2`.
unsafe fn partial_sorting_scan_left_to_right_32s_4k_omp(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
    mut d: i32,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let ib = buckets.offset(2 * k);
        let dn = buckets;
        let c = at!(t, n - 1);
        let lt = at!(t, n - 2) < c;
        let dst = at!(ib, c);
        at!(ib, c) = dst + 1;
        at!(sa, dst) = ((n - 1) as i32) | sbit(lt) | SUFFIX_GROUP_MARKER;
        d += 1;
        at!(dn, b2(c, isize::from(lt))) = d;
        partial_sorting_scan_left_to_right_32s_4k(t, sa, k, buckets, d, 0, n)
    }
}

/// # Safety
/// `sa[0..n]` and `buckets[0..k]` valid; `n >= 2`.
unsafe fn partial_sorting_scan_left_to_right_32s_1k_omp(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    buckets: *mut i32,
) {
    // SAFETY: see function contract.
    unsafe {
        let c = at!(t, n - 1);
        let dst = at!(buckets, c);
        at!(buckets, c) = dst + 1;
        at!(sa, dst) = ((n - 1) as i32) | sbit(at!(t, n - 2) < c);
        partial_sorting_scan_left_to_right_32s_1k(t, sa, buckets, 0, n);
    }
}

/// # Safety
/// `buckets[0..6k]` valid and describing in-bounds ranges of `sa`.
unsafe fn partial_sorting_shift_markers_32s_6k(sa: *mut i32, k: isize, buckets: *const i32) {
    // SAFETY: see function contract.
    unsafe {
        let temp = buckets.offset(4 * k);
        let mut c = k - 1;
        while c >= 1 {
            let mut s = SAINT_MIN;
            let mut i = at!(buckets, b4(c, 0)) as isize - 1;
            let j = at!(temp, b2(c - 1, 0)) as isize;
            while i >= j + 3 {
                pfw!(sa, i - PD);
                for x in 0..4 {
                    let p = at!(sa, i - x);
                    at!(sa, i - x) = p ^ ((p ^ s) & SAINT_MIN);
                    s = p;
                }
                i -= 4;
            }
            while i >= j {
                let p = at!(sa, i);
                at!(sa, i) = p ^ ((p ^ s) & SAINT_MIN);
                s = p;
                i -= 1;
            }
            c -= 1;
        }
    }
}

/// # Safety
/// `sa[0..n]` valid.
unsafe fn partial_sorting_shift_markers_32s_4k(sa: *mut i32, n: isize) {
    // SAFETY: see function contract.
    unsafe {
        let mut s = SUFFIX_GROUP_MARKER;
        let mut i = n - 1;
        while i >= 3 {
            pfw!(sa, i - PD);
            for x in 0..4 {
                let p = at!(sa, i - x);
                let q = ((p & SUFFIX_GROUP_MARKER) ^ s) & gbit(p > 0);
                s ^= q;
                at!(sa, i - x) = p ^ q;
            }
            i -= 4;
        }
        while i >= 0 {
            let p = at!(sa, i);
            let q = ((p & SUFFIX_GROUP_MARKER) ^ s) & gbit(p > 0);
            s ^= q;
            at!(sa, i) = p ^ q;
            i -= 1;
        }
    }
}

/// # Safety
/// `buckets[0..6k]` valid.
unsafe fn partial_sorting_shift_buckets_32s_6k(k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        let temp = buckets.offset(4 * k);
        for c in 0..k {
            let i = b2(c, 0);
            at!(buckets, 2 * i) = at!(temp, i);
            at!(buckets, 2 * i + 1) = at!(temp, i + 1);
        }
    }
}

/// # Safety
/// Partial-sorting invariants of `libsais`; `buckets[0..6k]` valid.
unsafe fn partial_sorting_scan_right_to_left_32s_6k(
    t: *const i32,
    sa: *mut i32,
    buckets: *mut i32,
    mut d: i32,
    start: isize,
    size: isize,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let mut i = start + size - 1;
        while i > start + 2 * PD {
            pfr!(sa, i - 3 * PD);
            let s0 = at!(sa, i - 2 * PD) & SAINT_MAX;
            pfr!(t, s0 - 1);
            pfr!(t, s0 - 2);
            let s1 = at!(sa, i - 2 * PD - 1) & SAINT_MAX;
            pfr!(t, s1 - 1);
            pfr!(t, s1 - 2);
            let p0 = at!(sa, i - PD) & SAINT_MAX;
            pfw!(buckets, b4(at!(t, p0 - i32::from(p0 > 0)), 0));
            let p1 = at!(sa, i - PD - 1) & SAINT_MAX;
            pfw!(buckets, b4(at!(t, p1 - i32::from(p1 > 0)), 0));
            for x in 0..2 {
                let p = at!(sa, i - x);
                d += i32::from(p < 0);
                let q = (p & SAINT_MAX) as isize - 1;
                let tq = at!(t, q);
                let bv = buckets.offset(b4(tq, isize::from(at!(t, q - 1) > tq)));
                let dst = *bv - 1;
                *bv = dst;
                at!(sa, dst) = (q as i32) | sbit(*bv.add(2) != d);
                *bv.add(2) = d;
            }
            i -= 2;
        }
        while i >= start {
            let p = at!(sa, i);
            d += i32::from(p < 0);
            let q = (p & SAINT_MAX) as isize - 1;
            let tq = at!(t, q);
            let bv = buckets.offset(b4(tq, isize::from(at!(t, q - 1) > tq)));
            let dst = *bv - 1;
            *bv = dst;
            at!(sa, dst) = (q as i32) | sbit(*bv.add(2) != d);
            *bv.add(2) = d;
            i -= 1;
        }
        d
    }
}

/// # Safety
/// Partial-sorting invariants of `libsais`; `buckets[0..4k]` valid.
unsafe fn partial_sorting_scan_right_to_left_32s_4k(
    t: *const i32,
    sa: *mut i32,
    k: isize,
    buckets: *mut i32,
    mut d: i32,
    start: isize,
    size: isize,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let ib = buckets.offset(3 * k);
        let dn = buckets;
        macro_rules! step {
            ($idx:expr) => {{
                let idx = $idx;
                let mut p = at!(sa, idx);
                if p > 0 {
                    at!(sa, idx) = 0;
                    d += p >> (SUFFIX_GROUP_BIT - 1);
                    p &= !SUFFIX_GROUP_MARKER;
                    let c = at!(t, p - 1);
                    let gt = at!(t, p - 2) > c;
                    let v = b2(c, isize::from(gt));
                    let dst = at!(ib, c) - 1;
                    at!(ib, c) = dst;
                    at!(sa, dst) = (p - 1) | sbit(gt) | gbit(at!(dn, v) != d);
                    at!(dn, v) = d;
                }
            }};
        }
        let mut i = start + size - 1;
        while i > start + 2 * PD {
            pfw!(sa, i - 3 * PD);
            for x in 0..2 {
                let s = at!(sa, i - 2 * PD - x);
                let ts = if s > 0 { s & !SUFFIX_GROUP_MARKER } else { 2 };
                pfr!(t, ts - 1);
                pfr!(t, ts - 2);
            }
            for x in 0..2 {
                let s = at!(sa, i - PD - x);
                if s > 0 {
                    let ts = at!(t, (s & !SUFFIX_GROUP_MARKER) - 1);
                    pfw!(ib, ts);
                    pfw!(dn, b2(ts, 0));
                }
            }
            step!(i);
            step!(i - 1);
            i -= 2;
        }
        while i >= start {
            step!(i);
            i -= 1;
        }
        d
    }
}

/// # Safety
/// Partial-sorting invariants of `libsais`; `induction_bucket[0..k]` valid.
unsafe fn partial_sorting_scan_right_to_left_32s_1k(
    t: *const i32,
    sa: *mut i32,
    induction_bucket: *mut i32,
    start: isize,
    size: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        macro_rules! step {
            ($idx:expr) => {{
                let idx = $idx;
                let p = at!(sa, idx);
                if p > 0 {
                    at!(sa, idx) = 0;
                    let c = at!(t, p - 1);
                    let dst = at!(ib, c) - 1;
                    at!(ib, c) = dst;
                    at!(sa, dst) = (p - 1) | sbit(at!(t, p - 2) > c);
                }
            }};
        }
        let mut i = start + size - 1;
        while i > start + 2 * PD {
            pfw!(sa, i - 3 * PD);
            for x in 0..2 {
                let s = at!(sa, i - 2 * PD - x);
                let ts = if s > 0 { s } else { 1 };
                pfr!(t, ts - 1);
            }
            for x in 0..2 {
                let s = at!(sa, i - PD - x);
                let ts = if s > 0 { s } else { 2 };
                pfw!(ib, at!(t, ts - 1));
                pfr!(t, ts - 2);
            }
            step!(i);
            step!(i - 1);
            i -= 2;
        }
        while i >= start {
            step!(i);
            i -= 1;
        }
    }
}

/// # Safety
/// `sa[0..n]` valid.
unsafe fn partial_sorting_gather_lms_suffixes_32s_4k(sa: *mut i32, n: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut l = 0isize;
        let mut i = 0isize;
        while i < n {
            let s = at!(sa, i) as u32;
            at!(sa, l) = (s.wrapping_sub(SUFFIX_GROUP_MARKER as u32) & !(SUFFIX_GROUP_MARKER as u32))
                as i32;
            l += isize::from((s as i32) < 0);
            i += 1;
        }
        l
    }
}

/// # Safety
/// `sa[0..n]` valid.
unsafe fn partial_sorting_gather_lms_suffixes_32s_1k(sa: *mut i32, n: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut l = 0isize;
        let mut i = 0isize;
        while i < n {
            let s = at!(sa, i);
            at!(sa, l) = s & SAINT_MAX;
            l += isize::from(s < 0);
            i += 1;
        }
        l
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..6k]` valid.
#[allow(clippy::too_many_arguments)]
unsafe fn induce_partial_order_32s_6k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
    first_lms_suffix: isize,
    left_suffixes_count: isize,
    par: ParRef<'_>,
) {
    // SAFETY: see function contract.
    unsafe {
        if let Some(p) = par {
            let d = p.partial_l2r_6k(t, sa, n, buckets, left_suffixes_count, 0);
            p.shift_markers_6k(sa, k, buckets);
            partial_sorting_shift_buckets_32s_6k(k, buckets);
            p.partial_r2l_6k(t, sa, n, buckets, first_lms_suffix, left_suffixes_count, d);
            return;
        }
        let d = partial_sorting_scan_left_to_right_32s_6k_omp(t, sa, n, buckets, left_suffixes_count, 0);
        partial_sorting_shift_markers_32s_6k(sa, k, buckets);
        partial_sorting_shift_buckets_32s_6k(k, buckets);
        let scan_start = left_suffixes_count + 1;
        let scan_end = n - first_lms_suffix;
        partial_sorting_scan_right_to_left_32s_6k(t, sa, buckets, d, scan_start, scan_end - scan_start);
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..4k]` valid.
unsafe fn induce_partial_order_32s_4k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    buckets: *mut i32,
    par: ParRef<'_>,
) {
    // SAFETY: see function contract.
    unsafe {
        zero(buckets, 2 * k);
        let d = partial_sorting_scan_left_to_right_32s_4k_omp(t, sa, n, k, buckets, 0);
        partial_sorting_shift_markers_32s_4k(sa, n);
        partial_sorting_scan_right_to_left_32s_4k(t, sa, k, buckets, d, 0, n);
        match par {
            Some(p) => p.gather_lms_4k(sa, n),
            None => {
                partial_sorting_gather_lms_suffixes_32s_4k(sa, n);
            }
        }
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..2k]` valid.
unsafe fn induce_partial_order_32s_2k(t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        partial_sorting_scan_left_to_right_32s_1k_omp(t, sa, n, buckets.offset(k));
        partial_sorting_scan_right_to_left_32s_1k(t, sa, buckets, 0, n);
        partial_sorting_gather_lms_suffixes_32s_1k(sa, n);
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..k]` valid.
unsafe fn induce_partial_order_32s_1k(t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        count_suffixes_32s(t, n, k, buckets);
        initialize_buckets_start_32s_1k(k, buckets);
        partial_sorting_scan_left_to_right_32s_1k_omp(t, sa, n, buckets);

        count_suffixes_32s(t, n, k, buckets);
        initialize_buckets_end_32s_1k(k, buckets);
        partial_sorting_scan_right_to_left_32s_1k(t, sa, buckets, 0, n);

        partial_sorting_gather_lms_suffixes_32s_1k(sa, n);
    }
}

// ============================================================================
// LMS renaming
// ============================================================================

/// Names sorted LMS substrings (`name | SAINT_MIN` at `sa[m + (p >> 1)]`), returning the count.
///
/// # Safety
/// `sa[0..m + (p_max >> 1)]` valid.
pub(crate) unsafe fn renumber_lms_suffixes_8u(sa: *mut i32, m: isize) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        let mut name = 0i32;
        let mut i = 0isize;
        while i < m - PD - 3 {
            pfr!(sa, i + 2 * PD);
            pfw!(sam, (at!(sa, i + PD) & SAINT_MAX) >> 1);
            pfw!(sam, (at!(sa, i + PD + 1) & SAINT_MAX) >> 1);
            pfw!(sam, (at!(sa, i + PD + 2) & SAINT_MAX) >> 1);
            pfw!(sam, (at!(sa, i + PD + 3) & SAINT_MAX) >> 1);
            for x in 0..4 {
                let p = at!(sa, i + x);
                at!(sam, (p & SAINT_MAX) >> 1) = name | SAINT_MIN;
                name += i32::from(p < 0);
            }
            i += 4;
        }
        while i < m {
            let p = at!(sa, i);
            at!(sam, (p & SAINT_MAX) >> 1) = name | SAINT_MIN;
            name += i32::from(p < 0);
            i += 1;
        }
        name
    }
}

/// # Safety
/// `sa[0..m + (n >> 1)]` and `sa[..l]` valid.
unsafe fn gather_marked_lms_suffixes(sa: *mut i32, m: isize, mut l: isize, size: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        l -= 1;
        let mut i = m + size - 1;
        while i >= m + 3 {
            pfr!(sa, i - PD);
            for x in 0..4 {
                let s = at!(sa, i - x);
                at!(sa, l) = s & SAINT_MAX;
                l -= isize::from(s < 0);
            }
            i -= 4;
        }
        while i >= m {
            let s = at!(sa, i);
            at!(sa, l) = s & SAINT_MAX;
            l -= isize::from(s < 0);
            i -= 1;
        }
        l + 1
    }
}

/// Renames sorted LMS substrings and (if any duplicates) compacts the reduced string into
/// `sa[n + fs - m .. n + fs]`. Returns the number of distinct names.
///
/// # Safety
/// `sa[0..n + fs]` valid; `sa[0..m]` holds the sorted, group-marked LMS suffixes.
pub(crate) unsafe fn renumber_and_gather_lms_suffixes(
    sa: *mut i32,
    n: isize,
    m: isize,
    fs: isize,
    rt: Option<ResolveTeam<'_, '_>>,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        zero(sa.offset(m), n >> 1);
        let name = renumber_lms_suffixes_8u(sa, m) as isize;
        let name = resolve_nonunique_lms_suffixes(sa, n, m, name, true, rt);
        if name < m {
            gather_marked_lms_suffixes(sa, m, n + fs, n >> 1);
        } else {
            for i in 0..m {
                at!(sa, i) &= SAINT_MAX;
            }
        }
        name
    }
}

/// Renumbers the block `sa[start..end]` of the sorted LMS suffixes. `name` is the name of the
/// block's first group and `p3` the original value of `sa[start - 1]` (`0` for the first block),
/// so that consecutive blocks give exactly the single-pass result. Returns the next name.
///
/// # Safety
/// `sa[0..m]` and `sa[m .. m + (p_max >> 1)]` valid; `0 <= start <= end <= m`.
unsafe fn renumber_distinct_lms_suffixes_32s_4k(
    sa: *mut i32,
    m: isize,
    mut name: i32,
    mut p3: i32,
    start: isize,
    end: isize,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        let mut i = start;
        while i < end - PD - 3 {
            pfw!(sa, i + 2 * PD);
            pfw!(sam, (at!(sa, i + PD) & SAINT_MAX) >> 1);
            pfw!(sam, (at!(sa, i + PD + 1) & SAINT_MAX) >> 1);
            pfw!(sam, (at!(sa, i + PD + 2) & SAINT_MAX) >> 1);
            pfw!(sam, (at!(sa, i + PD + 3) & SAINT_MAX) >> 1);
            for x in 0..4 {
                let p = at!(sa, i + x);
                let pm = p & SAINT_MAX;
                at!(sa, i + x) = pm;
                at!(sam, pm >> 1) = name | (p & p3 & SAINT_MIN);
                name += i32::from(p < 0);
                p3 = p;
            }
            i += 4;
        }
        while i < end {
            let p = at!(sa, i);
            let pm = p & SAINT_MAX;
            at!(sa, i) = pm;
            at!(sam, pm >> 1) = name | (p & p3 & SAINT_MIN);
            name += i32::from(p < 0);
            p3 = p;
            i += 1;
        }
        name
    }
}

/// Number of negative entries of `p[start..end]` (C `libsais_count_negative_marked_suffixes`).
///
/// # Safety
/// `p[start..end]` valid.
unsafe fn count_negative_marked(p: *const i32, start: isize, end: isize) -> isize {
    // SAFETY: see function contract.
    unsafe { (start..end).map(|i| isize::from(at!(p, i) < 0)).sum() }
}

/// Number of zero entries of `p[start..end]` (C `libsais_count_zero_marked_suffixes`).
///
/// # Safety
/// `p[start..end]` valid.
unsafe fn count_zero_marked(p: *const i32, start: isize, end: isize) -> isize {
    // SAFETY: see function contract.
    unsafe { (start..end).map(|i| isize::from(at!(p, i) == 0)).sum() }
}

/// # Safety
/// `sa[m .. m + size]` valid.
unsafe fn mark_distinct_lms_suffixes_32s(sa: *mut i32, m: isize, size: isize) {
    // SAFETY: see function contract.
    unsafe {
        let mut mask = SAINT_MAX;
        let mut i = m;
        while i < m + size - 3 {
            pfw!(sa, i + PD);
            for x in 0..4 {
                let p = at!(sa, i + x);
                at!(sa, i + x) = p & mask;
                if p != 0 {
                    mask = p | SAINT_MAX;
                }
            }
            i += 4;
        }
        while i < m + size {
            let p = at!(sa, i);
            at!(sa, i) = p & mask;
            if p != 0 {
                mask = p | SAINT_MAX;
            }
            i += 1;
        }
    }
}

/// # Safety
/// `sa[m .. m + size]` valid.
unsafe fn clamp_lms_suffixes_length_32s(sa: *mut i32, m: isize, size: isize) {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        for i in 0..size {
            let v = at!(sam, i);
            at!(sam, i) = if v < 0 { v & SAINT_MAX } else { 0 };
        }
    }
}

/// # Safety
/// `sa[0..n]` valid; `sa[0..m]` holds sorted, group-marked LMS suffixes.
unsafe fn renumber_and_mark_distinct_lms_suffixes_32s_4k(sa: *mut i32, n: isize, m: isize, par: ParRef<'_>) -> isize {
    // SAFETY: see function contract.
    unsafe {
        zero(sa.offset(m), n >> 1);
        let name = match par {
            Some(p) => p.renumber_distinct_4k(sa, m),
            None => renumber_distinct_lms_suffixes_32s_4k(sa, m, 1, 0, 0, m),
        } as isize
            - 1;
        let name = resolve_nonunique_lms_suffixes(sa, n, m, name, false, par_resolve(par));
        if name < m {
            mark_distinct_lms_suffixes_32s(sa, m, n >> 1);
        }
        name
    }
}

/// Compares the LMS substrings at `p` and `q` (both of length `len`); returns `SAINT_MIN` if
/// they differ and `0` if they are equal.
///
/// # Safety
/// `t[p .. p + len]` and `t[q .. q + len]` valid; `len >= 1`.
#[inline(always)]
unsafe fn lms_diff(t: *const i32, p: isize, q: isize, len: isize) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let mut l = 0isize;
        loop {
            if at!(t, p + l) != at!(t, q + l) {
                break;
            }
            l += 1;
            if l >= len {
                break;
            }
        }
        ((l - len) as i32) & SAINT_MIN
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]` valid; `sa[0..m]` holds the sorted LMS suffixes.
unsafe fn renumber_and_mark_distinct_lms_suffixes_32s_1k(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    m: isize,
    par: ParRef<'_>,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        gather_lms_suffixes_32s(t, sa, n);
        zero(sa.offset(m), n - m - m);

        let mut i = n - m;
        while i < n - 1 - PD - 3 {
            pfr!(sa, i + 2 * PD);
            pfw!(sam, at!(sa, i + PD) as u32 >> 1);
            pfw!(sam, at!(sa, i + PD + 1) as u32 >> 1);
            pfw!(sam, at!(sa, i + PD + 2) as u32 >> 1);
            pfw!(sam, at!(sa, i + PD + 3) as u32 >> 1);
            for x in 0..4 {
                let a = at!(sa, i + x);
                let b = at!(sa, i + x + 1);
                at!(sam, a as u32 >> 1) = (b - a + 1).wrapping_add(SAINT_MIN);
            }
            i += 4;
        }
        while i < n - 1 {
            let a = at!(sa, i);
            let b = at!(sa, i + 1);
            at!(sam, a as u32 >> 1) = (b - a + 1).wrapping_add(SAINT_MIN);
            i += 1;
        }
        at!(sam, at!(sa, n - 1) as u32 >> 1) = 1i32.wrapping_add(SAINT_MIN);

        clamp_lms_suffixes_length_32s(sa, m, n >> 1);

        let mut name = 1i32;
        let mut p = at!(sa, 0) as isize;
        let mut plen = at!(sam, p >> 1) as isize;
        let mut pdiff = SAINT_MIN;
        let mut i = 1isize;
        while i < m - PD - 1 {
            pfr!(sa, i + 2 * PD);
            let n0 = at!(sa, i + PD);
            pfw!(sam, n0 as u32 >> 1);
            pfr!(t, n0);
            let n1 = at!(sa, i + PD + 1);
            pfw!(sam, n1 as u32 >> 1);
            pfr!(t, n1);

            let q = at!(sa, i) as isize;
            let qlen = at!(sam, q >> 1) as isize;
            let mut qdiff = SAINT_MIN;
            if plen == qlen {
                qdiff = lms_diff(t, p, q, qlen);
            }
            at!(sam, p >> 1) = name | (pdiff & qdiff);
            name += i32::from(qdiff < 0);

            p = at!(sa, i + 1) as isize;
            plen = at!(sam, p >> 1) as isize;
            pdiff = SAINT_MIN;
            if qlen == plen {
                pdiff = lms_diff(t, q, p, plen);
            }
            at!(sam, q >> 1) = name | (qdiff & pdiff);
            name += i32::from(pdiff < 0);
            i += 2;
        }
        while i < m {
            let q = at!(sa, i) as isize;
            let qlen = at!(sam, q >> 1) as isize;
            let mut qdiff = SAINT_MIN;
            if plen == qlen {
                qdiff = lms_diff(t, p, q, plen);
            }
            at!(sam, p >> 1) = name | (pdiff & qdiff);
            name += i32::from(qdiff < 0);
            p = q;
            plen = qlen;
            pdiff = qdiff;
            i += 1;
        }
        at!(sam, p >> 1) = name | pdiff;
        name += 1;

        let name = resolve_nonunique_lms_suffixes(sa, n, m, name as isize - 1, false, par_resolve(par)) + 1;
        if name <= m {
            mark_distinct_lms_suffixes_32s(sa, m, n >> 1);
        }
        name - 1
    }
}

// ============================================================================
// Direct resolution of tied (non-unique) LMS suffix groups (libsais 2.12)
// ============================================================================

const NONUNIQUE_PREFETCH_GROUPS: isize = 16;
const NONUNIQUE_PREFETCH_MEMBERS: isize = 32;
const NONUNIQUE_DEFERRED_STEPS: isize = 16;
const NONUNIQUE_BUDGET_STEPS: isize = 4;
const NONUNIQUE_SAMPLES: isize = 512;
const NONUNIQUE_SPLIT_SIZE: isize = 128;
/// Sampling limit of the resolver on one thread; C uses 5 (6 below 262144 suffixes) on a team.
const NONUNIQUE_LIMIT: isize = 4;

/// One member of a tied LMS group being sorted by its sequence of following LMS names.
#[repr(C)]
#[derive(Clone, Copy)]
struct Nonunique {
    name: i32,
    cursor: i32,
    index: i32,
}

/// Shared state of the tied-group sorter (`sam[slots]` holds a non-zero sentinel).
struct Resolver {
    sa: *mut i32,
    sam: *const i32,
    slots: isize,
    scratch: *mut Nonunique,
    capacity: isize,
}

/// Advances from name slot `c` to the next LMS suffix in text order; returns its slot and name
/// (`-1` past the last LMS suffix).
///
/// # Safety
/// `sam[c + 1 ..= slots]` valid with `sam[slots] != 0`.
#[inline(always)]
unsafe fn next_lms_name(sam: *const i32, slots: isize, c: isize) -> (isize, i32) {
    // SAFETY: see function contract (the sentinel bounds the scan).
    unsafe {
        let mut s = c + 1;
        while at!(sam, s) == 0 {
            s += 1;
        }
        (s, if s < slots { at!(sam, s) & SAINT_MAX } else { -1 })
    }
}

/// # Safety
/// `su[0..count]` valid; cursors in `0..slots`.
unsafe fn advance_nonunique(
    sam: *const i32,
    slots: isize,
    su: *mut Nonunique,
    count: isize,
    mut budget: isize,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        for i in 0..count {
            let e = &mut *su.offset(i);
            let c = e.cursor as isize;
            let (s, name) = next_lms_name(sam, slots, c);
            e.name = name;
            e.cursor = s as i32;
            budget -= 1 + ((s - c) >> 4);
        }
        budget
    }
}

/// # Safety
/// `su[0..count]` valid, `count >= 2`.
unsafe fn advance_equal_nonunique(
    sam: *const i32,
    slots: isize,
    su: *mut Nonunique,
    count: isize,
    mut budget: isize,
    limit: isize,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let mut i = count;
        while i == count && budget >= limit {
            budget = advance_nonunique(sam, slots, su, count, budget);
            let n0 = (*su).name;
            i = 1;
            while i < count && (*su.offset(i)).name == n0 {
                i += 1;
            }
        }
        budget
    }
}

/// # Safety
/// `su[lo..hi]` valid.
unsafe fn partition_nonunique(su: *mut Nonunique, lo: isize, hi: isize, v: i32) -> (isize, isize) {
    // SAFETY: see function contract.
    unsafe {
        let mut lt = lo;
        for i in lo..hi {
            let e = *su.offset(i);
            *su.offset(i) = *su.offset(lt);
            *su.offset(lt) = e;
            lt += isize::from(e.name < v);
        }
        let mut gt = lt;
        for i in lt..hi {
            let e = *su.offset(i);
            *su.offset(i) = *su.offset(gt);
            *su.offset(gt) = e;
            gt += isize::from(e.name == v);
        }
        (lt, gt)
    }
}

/// Radix-distributes `su[lo..hi]` by name; pushes multi-member buckets on `stack`.
/// Returns the new stack top, or `-1` if all names are equal.
///
/// # Safety
/// `buffer[0..hi - lo]`, `buckets[0..2 * (hi - lo)]` and the stack growth are valid.
unsafe fn split_nonunique(
    su: *mut Nonunique,
    lo: isize,
    hi: isize,
    buffer: *mut Nonunique,
    buckets: *mut i32,
    stack: *mut i32,
    mut top: isize,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let size = hi - lo;
        let mut min = (*su.offset(lo)).name;
        let mut max = min;
        for i in lo + 1..hi {
            let n = (*su.offset(i)).name;
            min = min.min(n);
            max = max.max(n);
        }
        if min == max {
            return -1;
        }
        let mut bits = 0u32;
        while (1isize << bits) < size {
            bits += 1;
        }
        let range = (i64::from(max) - i64::from(min)) as u64;
        let mut shift = 0u32;
        while (range >> shift) >> bits != 0 {
            shift += 1;
        }
        let count = (range >> shift) as isize + 1;
        let key = |n: i32| ((i64::from(n) - i64::from(min)) as u64 >> shift) as isize;

        zero(buckets, count);
        for i in lo..hi {
            at!(buckets, key((*su.offset(i)).name)) += 1;
        }
        let mut sum = 0i32;
        for b in 0..count {
            let c = at!(buckets, b);
            at!(buckets, b) = sum;
            sum += c;
        }
        for i in lo..hi {
            let e = *su.offset(i);
            let kb = key(e.name);
            let p = at!(buckets, kb);
            at!(buckets, kb) = p + 1;
            *buffer.offset(p as isize) = e;
        }
        std::ptr::copy_nonoverlapping(buffer, su.offset(lo), size as usize);

        let mut sum = 0isize;
        for b in 0..count {
            let end = at!(buckets, b) as isize;
            if end - sum > 1 {
                at!(stack, top) = (lo + sum) as i32;
                at!(stack, top + 1) = (lo + end) as i32;
                top += 2;
            }
            sum = end;
        }
        top
    }
}

impl Resolver {
    /// # Safety
    /// `sa[group_start .. group_start + 2]` valid.
    unsafe fn sort_pair(&self, group_start: isize, mut budget: isize, limit: isize) -> isize {
        // SAFETY: see function contract.
        unsafe {
            let (sa, sam, slots) = (self.sa, self.sam, self.slots);
            let p0 = at!(sa, group_start) & SAINT_MAX;
            let p1 = at!(sa, group_start + 1) & SAINT_MAX;
            let (mut c0, mut c1) = ((p0 >> 1) as isize, (p1 >> 1) as isize);
            let (mut n0, mut n1);
            loop {
                let (s0, a) = next_lms_name(sam, slots, c0);
                let (s1, b) = next_lms_name(sam, slots, c1);
                n0 = a;
                n1 = b;
                budget -= 2 + ((s0 - c0) >> 4) + ((s1 - c1) >> 4);
                c0 = s0;
                c1 = s1;
                if n0 != n1 || budget < limit {
                    break;
                }
            }
            if budget >= limit {
                at!(sa, group_start) = if n0 < n1 { p0 } else { p1 };
                at!(sa, group_start + 1) = if n0 < n1 { p1 } else { p0 };
            }
            budget
        }
    }

    /// Sorts one tied group in place (writes back only if it finished within `limit`).
    ///
    /// # Safety
    /// `sa[group_start .. group_start + group_size]` valid, `4 * group_size <= capacity`.
    unsafe fn sort_group(&self, group_start: isize, group_size: isize, mut budget: isize, limit: isize) -> isize {
        if group_size == 2 {
            // SAFETY: forwarded contract.
            return unsafe { self.sort_pair(group_start, budget, limit) };
        }
        // SAFETY: see function contract; scratch layout is `su[0..gs]`, `stack[0..gs]`,
        // split buffer `[4gs, 7gs)` and split buckets `[7gs, 9gs)` (i32 units).
        unsafe {
            let (sa, sam, slots, su) = (self.sa, self.sam, self.slots, self.scratch);
            let stack = su.offset(group_size) as *mut i32;
            for i in 0..group_size {
                let p = at!(sa, group_start + i) & SAINT_MAX;
                let e = &mut *su.offset(i);
                e.cursor = p >> 1;
                e.index = p;
            }
            budget = advance_equal_nonunique(sam, slots, su, group_size, budget, limit);

            at!(stack, 0) = 0;
            at!(stack, 1) = group_size as i32;
            let mut top = 2isize;
            while top > 0 && budget >= limit {
                let hi = at!(stack, top - 1) as isize;
                let lo = at!(stack, top - 2) as isize;
                top -= 2;

                if hi - lo == 2 {
                    while (*su.offset(lo)).name == (*su.offset(lo + 1)).name && budget >= limit {
                        budget = advance_nonunique(sam, slots, su.offset(lo), 2, budget);
                    }
                    if (*su.offset(lo)).name > (*su.offset(lo + 1)).name {
                        std::ptr::swap(su.offset(lo), su.offset(lo + 1));
                    }
                    continue;
                }
                if hi - lo >= NONUNIQUE_SPLIT_SIZE && 9 * group_size <= self.capacity {
                    let split = split_nonunique(
                        su,
                        lo,
                        hi,
                        stack.offset(group_size) as *mut Nonunique,
                        stack.offset(4 * group_size),
                        stack,
                        top,
                    );
                    if split >= 0 {
                        budget -= hi - lo;
                        top = split;
                        continue;
                    }
                }
                let a = (*su.offset(lo)).name;
                let b = (*su.offset(lo + ((hi - lo) >> 1))).name;
                let c = (*su.offset(hi - 1)).name;
                let (x, y) = if a < b { (a, b) } else { (b, a) };
                let v = if c < x {
                    x
                } else if c > y {
                    y
                } else {
                    c
                };
                let (lt, gt) = partition_nonunique(su, lo, hi, v);
                if lt - lo > 1 {
                    budget -= lt - lo;
                    at!(stack, top) = lo as i32;
                    at!(stack, top + 1) = lt as i32;
                    top += 2;
                }
                if hi - gt > 1 {
                    budget -= hi - gt;
                    at!(stack, top) = gt as i32;
                    at!(stack, top + 1) = hi as i32;
                    top += 2;
                }
                if gt - lt > 1 {
                    budget = advance_equal_nonunique(sam, slots, su.offset(lt), gt - lt, budget, limit);
                    at!(stack, top) = lt as i32;
                    at!(stack, top + 1) = gt as i32;
                    top += 2;
                }
            }
            if budget >= limit {
                for i in 0..group_size {
                    at!(sa, group_start + i) = (*su.offset(i)).index;
                }
            }
            budget
        }
    }

    /// First pass over the groups `g_start..g_end`; groups over their per-group step limit are
    /// deferred (their size is negated in `records`); returns the budget left and the deferred count.
    ///
    /// # Safety
    /// `records[0..2 * groups]` valid.
    unsafe fn sort_all(&self, records: *mut i32, g_start: isize, g_end: isize, mut budget: isize) -> (isize, isize) {
        // SAFETY: see function contract.
        unsafe {
            let mut deferred = 0isize;
            let mut g = g_start;
            while g < g_end && budget >= 0 {
                if g + NONUNIQUE_PREFETCH_GROUPS < g_end {
                    let pg = g + NONUNIQUE_PREFETCH_GROUPS;
                    let mut p = at!(records, 2 * pg) as isize;
                    let q = (p + at!(records, 2 * pg + 1) as isize).min(p + NONUNIQUE_PREFETCH_MEMBERS);
                    while p < q {
                        pfr!(self.sam, ((at!(self.sa, p) & SAINT_MAX) >> 1) as isize + 1);
                        p += 1;
                    }
                }
                let group_start = at!(records, 2 * g) as isize;
                let group_size = at!(records, 2 * g + 1) as isize;
                let limit = if group_size < budget / NONUNIQUE_DEFERRED_STEPS {
                    budget - NONUNIQUE_DEFERRED_STEPS * group_size
                } else {
                    0
                };
                if 4 * group_size <= self.capacity {
                    budget = self.sort_group(group_start, group_size, budget, limit);
                }
                if 4 * group_size > self.capacity || (budget >= 0 && budget < limit) {
                    at!(records, 2 * g + 1) = -group_size as i32;
                    deferred += 1;
                }
                g += 1;
            }
            (budget, deferred)
        }
    }
}

/// # Safety
/// `sa[0..m + (n >> 1) + 1]` valid.
unsafe fn sample_nonunique_lms_suffixes(sa: *mut i32, n: isize, m: isize, marked: bool, limit: isize) -> bool {
    // SAFETY: see function contract.
    unsafe {
        let slots = n >> 1;
        let samples = (m >> 7).min(NONUNIQUE_SAMPLES);
        let stride = if samples > 0 { (m - 1) / samples } else { 0 };
        let mut steps = 0isize;
        let mut scanned = 0isize;
        let sam = sa.offset(m);
        at!(sam, slots) = SAINT_MIN;

        let mut i = 0isize;
        while i < samples * stride && scanned <= m && 8 * steps <= limit * samples {
            let p0 = at!(sa, i) & SAINT_MAX;
            let p1 = at!(sa, i + 1) & SAINT_MAX;
            let tied = if marked {
                at!(sa, i) >= 0
            } else {
                (at!(sam, p0 >> 1) & SAINT_MAX) == (at!(sam, p1 >> 1) & SAINT_MAX)
            };
            if tied {
                let (mut c0, mut c1) = ((p0 >> 1) as isize, (p1 >> 1) as isize);
                let mut t = 0isize;
                loop {
                    let (s0, n0) = next_lms_name(sam, slots, c0);
                    let (s1, n1) = next_lms_name(sam, slots, c1);
                    scanned += (s0 - c0) + (s1 - c1);
                    c0 = s0;
                    c1 = s1;
                    t += 1;
                    if n0 != n1 || t >= NONUNIQUE_DEFERRED_STEPS {
                        break;
                    }
                }
                steps += t;
            }
            i += stride;
        }
        scanned <= m && 8 * steps <= limit * samples
    }
}

/// Records `(start, size)` of every tied group (size >= 2) of group-end-marked `sa[0..m]` that
/// starts in `start..end` (C `libsais_gather_nonunique_lms_suffixes_8u`: a block skips the tail of
/// a group begun before it and finishes its own last group past `end`). Returns the number of
/// records, or `-1` when `capacity` is too small.
///
/// # Safety
/// `sa[0..m]` (the last entry group-end-marked) and `records[0..capacity]` valid; `end <= m`.
unsafe fn gather_nonunique_lms_suffixes_8u(
    sa: *const i32,
    records: *mut i32,
    capacity: isize,
    start: isize,
    end: isize,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let m = end;
        let mut i = start;
        let mut l = 0isize;
        if i > 0 {
            while i < m && at!(sa, i - 1) >= 0 {
                i += 1;
            }
        }
        let mut group_start = i;
        while i < m - 7 && l + 10 <= capacity {
            pfr!(sa, i + PD);
            let mut all_ends = !0i32;
            for x in 0..8 {
                all_ends &= at!(sa, i + x);
            }
            if group_start < i || all_ends >= 0 {
                for x in 0..8 {
                    let s = at!(sa, i + x);
                    at!(records, l) = group_start as i32;
                    at!(records, l + 1) = (i + x - group_start + 1) as i32;
                    // A group-end mark closes a tied group iff that group started before `i + x`.
                    l += isize::from(s < 0 && i + x > group_start) << 1;
                    if s < 0 {
                        group_start = i + x + 1;
                    }
                }
            } else {
                group_start = i + 8;
            }
            i += 8;
        }
        while i < m && l + 2 <= capacity {
            let s = at!(sa, i);
            at!(records, l) = group_start as i32;
            at!(records, l + 1) = (i - group_start + 1) as i32;
            l += isize::from(s < 0 && i > group_start) << 1;
            if s < 0 {
                group_start = i + 1;
            }
            i += 1;
        }
        if i < m {
            return -1;
        }
        if group_start < i {
            while at!(sa, i) >= 0 {
                i += 1;
            }
            if l + 2 > capacity {
                return -1;
            }
            at!(records, l) = group_start as i32;
            at!(records, l + 1) = (i - group_start + 1) as i32;
            l += 2;
        }
        l >> 1
    }
}

/// Records `(start, size)` of every tied group (size >= 2) of `sa[0..m]` that starts in
/// `start..end`, by comparing names (C `libsais_gather_nonunique_lms_suffixes_32s`: a block skips
/// the tail of a group begun before it and finishes its own last group past `end`). Returns the
/// number of records, or `-1` when `capacity` is too small.
///
/// # Safety
/// `sa[0..m]`, the name slots `sa[m..]` and `records[0..capacity]` valid; `start <= end <= m`.
unsafe fn gather_nonunique_lms_suffixes_32s(
    sa: *const i32,
    m: isize,
    records: *mut i32,
    capacity: isize,
    start: isize,
    end: isize,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        let mut i = start;
        let mut l = 0isize;
        let mut p = if i > 0 { at!(sam, at!(sa, i - 1) >> 1) & SAINT_MAX } else { -1 };
        if i > 0 {
            while i < end && (at!(sam, at!(sa, i) >> 1) & SAINT_MAX) == p {
                i += 1;
            }
        }
        let mut group_start = i;
        macro_rules! step {
            ($idx:expr) => {{
                let idx: isize = $idx;
                let q = at!(sam, at!(sa, idx) >> 1) & SAINT_MAX;
                at!(records, l) = group_start as i32;
                at!(records, l + 1) = (idx - group_start) as i32;
                l += isize::from(q != p && idx - group_start > 1) << 1;
                if q != p {
                    group_start = idx;
                }
                p = q;
            }};
        }
        while i < end - PD - 3 && l + 6 <= capacity {
            pfr!(sa, i + 2 * PD);
            for x in 0..4 {
                pfr!(sam, at!(sa, i + PD + x) >> 1);
            }
            step!(i);
            step!(i + 1);
            step!(i + 2);
            step!(i + 3);
            i += 4;
        }
        while i < end && l + 2 <= capacity {
            step!(i);
            i += 1;
        }
        if i < end {
            return -1;
        }
        if group_start < end {
            while i < m && (at!(sam, at!(sa, i) >> 1) & SAINT_MAX) == p {
                i += 1;
            }
            if i - group_start > 1 {
                if l + 2 > capacity {
                    return -1;
                }
                at!(records, l) = group_start as i32;
                at!(records, l + 1) = (i - group_start) as i32;
                l += 2;
            }
        }
        l >> 1
    }
}

/// Gives every suffix outside a deferred group its exact rank as name; deferred groups share one.
///
/// Names the suffixes of `sa[start..end]` (C `libsais_rank_nonunique_lms_suffixes` on one block).
///
/// # Safety
/// `sa[0..m]`, name slots and `records[0..2 * groups]` valid; `start <= end <= m`.
unsafe fn rank_nonunique_lms_suffixes(
    sa: *mut i32,
    m: isize,
    records: *const i32,
    groups: isize,
    start: isize,
    end: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        // First group ending after `start`.
        let (mut lo, mut hi) = (0isize, groups);
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if at!(records, 2 * mid) as isize + (at!(records, 2 * mid + 1) as isize).abs() <= start {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut i = start;
        let mut g = lo;
        while g <= groups && i < end {
            if g == groups || at!(records, 2 * g + 1) < 0 {
                let group_start = if g < groups { at!(records, 2 * g) as isize } else { end };
                let group_end = if g < groups { group_start - at!(records, 2 * g + 1) as isize } else { end };
                while i < group_start.min(end) {
                    if i + PD < end {
                        pfw!(sam, (at!(sa, i + PD) & SAINT_MAX) >> 1);
                    }
                    at!(sam, (at!(sa, i) & SAINT_MAX) >> 1) = (i as i32 + 1) | SAINT_MIN;
                    i += 1;
                }
                while i < group_end.min(end) {
                    at!(sam, (at!(sa, i) & SAINT_MAX) >> 1) = (group_start as i32 + 1) | SAINT_MIN;
                    i += 1;
                }
            }
            g += 1;
        }
    }
}

/// Restores group-based names after a failed resolution.
///
/// # Safety
/// `sa[0..m]`, name slots and `records[0..2 * groups]` valid.
unsafe fn rename_nonunique_lms_suffixes(sa: *mut i32, m: isize, records: *const i32, groups: isize, marked: bool) {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        let mut g = 0isize;
        let mut ties = 0isize;
        for i in 0..m {
            if i + PD < m {
                pfw!(sam, (at!(sa, i + PD) & SAINT_MAX) >> 1);
            }
            let (group_start, group_size) = if g < groups {
                (at!(records, 2 * g) as isize, at!(records, 2 * g + 1) as isize)
            } else {
                (m, 1)
            };
            let slot = (at!(sa, i) & SAINT_MAX) >> 1;
            if i < group_start {
                let name = (i - ties) as i32;
                at!(sam, slot) = if marked { name | SAINT_MIN } else { (name + 1) | SAINT_MIN };
            } else {
                let name = (group_start - ties) as i32;
                at!(sam, slot) = if marked { name | SAINT_MIN } else { name + 1 };
                if i == group_start + group_size - 1 {
                    ties += group_size - 1;
                    g += 1;
                }
            }
        }
    }
}

/// # Safety
/// `sa[0..n]` valid; `records` placed at `sa[m + (n >> 1) + 1]` with `2 * groups` entries.
#[allow(clippy::too_many_arguments)]
unsafe fn sort_nonunique_lms_suffixes(
    sa: *mut i32,
    n: isize,
    m: isize,
    name: isize,
    records: *mut i32,
    groups: isize,
    marked: bool,
    rt: Option<ResolveTeam<'_, '_>>,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let slots = n >> 1;
        let sam = sa.offset(m);
        at!(sam, slots) = SAINT_MIN;
        let r = Resolver {
            sa,
            sam,
            slots,
            scratch: records.offset(2 * groups) as *mut Nonunique,
            capacity: n - m - slots - 1 - 2 * groups,
        };
        let (mut budget, deferred) = match rt {
            Some(rt) if rt.split(groups, 1024) => rt.sort_all(&r, records, groups, NONUNIQUE_BUDGET_STEPS * m),
            _ => r.sort_all(records, 0, groups, NONUNIQUE_BUDGET_STEPS * m),
        };
        if budget < 0 {
            return name;
        }
        if deferred == 0 {
            return m;
        }

        match rt {
            Some(rt) if rt.split(m, 65536) => rt.rank(sa, m, records, groups),
            _ => rank_nonunique_lms_suffixes(sa, m, records, groups, 0, m),
        }

        let mut g = 0isize;
        while g < groups && budget >= 0 {
            if at!(records, 2 * g + 1) < 0 {
                let group_start = at!(records, 2 * g) as isize;
                let group_size = -(at!(records, 2 * g + 1) as isize);
                at!(records, 2 * g + 1) = group_size as i32;
                budget = if 4 * group_size <= r.capacity {
                    r.sort_group(group_start, group_size, budget, 0)
                } else {
                    -1
                };
                if budget >= 0 {
                    for i in 0..group_size {
                        at!(sam, (at!(sa, group_start + i) & SAINT_MAX) >> 1) =
                            (group_start as i32 + i as i32 + 1) | SAINT_MIN;
                    }
                }
            }
            g += 1;
        }
        while g < groups {
            if at!(records, 2 * g + 1) < 0 {
                at!(records, 2 * g + 1) = -at!(records, 2 * g + 1);
            }
            g += 1;
        }
        if budget >= 0 {
            return m;
        }
        rename_nonunique_lms_suffixes(sa, m, records, groups, marked);
        name
    }
}

/// Tries to fully sort the tied LMS suffix groups directly (avoiding a recursion level).
/// Returns `m` on success, otherwise `name` with valid group names restored.
///
/// # Safety
/// `sa[0..n]` valid; `sa[0..m]` sorted LMS suffixes; names in `sa[m .. m + (n >> 1)]`.
pub(crate) unsafe fn resolve_nonunique_lms_suffixes(
    sa: *mut i32,
    n: isize,
    m: isize,
    name: isize,
    marked: bool,
    rt: Option<ResolveTeam<'_, '_>>,
) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let slots = n >> 1;
        let ties = m - name;
        // C samples more generously on a team, whose resolver passes run in parallel.
        let limit = match rt {
            Some(rt) if rt.team.threads() > 1 => {
                if m < 262_144 {
                    6
                } else {
                    5
                }
            }
            _ => NONUNIQUE_LIMIT,
        };
        if ties > 0
            && m + slots < n
            && (ties <= (m >> 3) + (m >> 4)
                || (ties <= (m >> 3) * limit && sample_nonunique_lms_suffixes(sa, n, m, marked, limit)))
        {
            let records = sa.offset(m + slots + 1);
            let capacity = n - m - slots - 1;
            let groups = match rt {
                Some(rt) if rt.split(m, 65536) => rt.gather(sa, m, records, capacity, marked),
                _ if marked => gather_nonunique_lms_suffixes_8u(sa, records, capacity, 0, m),
                _ => gather_nonunique_lms_suffixes_32s(sa, m, records, capacity, 0, m),
            };
            if groups >= 0 {
                return sort_nonunique_lms_suffixes(sa, n, m, name, records, groups, marked, rt);
            }
        }
        name
    }
}

/// Thread team of the parallel resolver passes (C `libsais_gather_nonunique_lms_suffixes_omp`,
/// `libsais_sort_nonunique_lms_suffixes_omp` and `libsais_rank_nonunique_lms_suffixes_omp`).
#[derive(Clone, Copy)]
pub(crate) struct ResolveTeam<'a, 's> {
    pub(crate) team: &'a Team<'s>,
    /// Divides the size thresholds (`1` in production; tests use tiny thresholds).
    pub(crate) scale: isize,
}

impl ResolveTeam<'_, '_> {
    /// C `threads > 1 && len >= min`.
    fn split(self, len: isize, min: isize) -> bool {
        self.team.threads() > 1 && len >= min / self.scale
    }

    /// Every thread gathers the groups starting in its block of `sa[0..m]` into its share of
    /// `records`; the caller then moves the shares together. Returns the number of groups, or
    /// `-1` when a share overflowed (the resolution is then abandoned, as in C).
    ///
    /// # Safety
    /// As `gather_nonunique_lms_suffixes_8u` / `_32s` on `sa[0..m]`.
    unsafe fn gather(self, sa: *mut i32, m: isize, records: *mut i32, capacity: isize, marked: bool) -> isize {
        // SAFETY: see function contract.
        unsafe {
            let threads = self.team.threads();
            let share = (capacity / threads as isize) & -2;
            let counts: Vec<AtomicIsize> = (0..threads).map(|_| AtomicIsize::new(0)).collect();
            let (sp, rp) = (SPtr(sa), SPtr(records));
            self.team.run(&|tid| {
                let (s, z) = block_range(m as usize, threads, tid);
                let (s, e) = (s as isize, (s + z) as isize);
                // Each thread writes only its own share of `records`; `sa` is only read.
                let out = rp.get().offset(tid as isize * share);
                let count = if marked {
                    gather_nonunique_lms_suffixes_8u(sp.get(), out, share, s, e)
                } else {
                    gather_nonunique_lms_suffixes_32s(sp.get(), m, out, share, s, e)
                };
                counts[tid].store(count, Ordering::Relaxed);
            });
            let mut groups = 0isize;
            for (tid, count) in counts.iter().enumerate() {
                let count = count.load(Ordering::Relaxed);
                if count < 0 {
                    return -1;
                }
                if tid > 0 && count > 0 {
                    std::ptr::copy(records.offset(tid as isize * share), records.offset(2 * groups), 2 * count as usize);
                }
                groups += count;
            }
            groups
        }
    }

    /// The first sorting pass over blocks of groups, every thread with its share of the scratch
    /// space; returns the budget left (`-1` on failure) and the number of deferred groups, merged
    /// like C.
    ///
    /// # Safety
    /// As `Resolver::sort_all` on all groups.
    unsafe fn sort_all(self, r: &Resolver, records: *mut i32, groups: isize, budget: isize) -> (isize, isize) {
        // SAFETY: see function contract.
        unsafe {
            let threads = self.team.threads();
            let share = r.capacity / threads as isize;
            let lefts: Vec<AtomicIsize> = (0..threads).map(|_| AtomicIsize::new(0)).collect();
            let counts: Vec<AtomicIsize> = (0..threads).map(|_| AtomicIsize::new(0)).collect();
            let (sp, smp, rp, cp) = (SPtr(r.sa), SPtr(r.sam.cast_mut()), SPtr(records), SPtr(r.scratch as *mut i32));
            let slots = r.slots;
            self.team.run(&|tid| {
                let (s, z) = block_range(groups as usize, threads, tid);
                // Each thread reorders only the members of its own groups in `sa`, marks only its
                // own records and sorts in its own share of the scratch space; names are read.
                let mine = Resolver {
                    sa: sp.get(),
                    sam: smp.get(),
                    slots,
                    scratch: cp.get().offset(tid as isize * share) as *mut Nonunique,
                    capacity: share,
                };
                let (left, count) = mine.sort_all(rp.get(), s as isize, (s + z) as isize, budget);
                lefts[tid].store(left, Ordering::Relaxed);
                counts[tid].store(count, Ordering::Relaxed);
            });
            let (mut used, mut failed, mut deferred) = (0isize, false, 0isize);
            for (left, count) in lefts.iter().zip(&counts) {
                let left = left.load(Ordering::Relaxed);
                failed |= left < 0;
                if left >= 0 {
                    used = if budget - left < budget - used { used + (budget - left) } else { budget };
                }
                deferred += count.load(Ordering::Relaxed);
            }
            let budget = if failed || (deferred > 0 && used == budget) { -1 } else { budget - used };
            (budget, deferred)
        }
    }

    /// `rank_nonunique_lms_suffixes` on every thread's block of `sa[0..m]`.
    ///
    /// # Safety
    /// As `rank_nonunique_lms_suffixes` on `sa[0..m]`.
    unsafe fn rank(self, sa: *mut i32, m: isize, records: *const i32, groups: isize) {
        let threads = self.team.threads();
        let (sp, rp) = (SPtr(sa), SPtr(records.cast_mut()));
        self.team.run(&|tid| {
            let (s, z) = block_range(m as usize, threads, tid);
            // SAFETY: a thread writes only the name slots of the suffixes of its own block.
            unsafe { rank_nonunique_lms_suffixes(sp.get(), m, rp.get(), groups, s as isize, (s + z) as isize) };
        });
    }
}

// ============================================================================
// Unique LMS suffix compaction / reconstruction
// ============================================================================

/// Renumbers the block `sa[start..end]` of the sorted LMS suffixes and marks the unique ones in
/// `t` (C `libsais_renumber_unique_and_nonunique_lms_suffixes_32s`). `f` is the number of unique
/// suffixes in `sa[0..start]`; returns the number in `sa[0..end]`.
///
/// # Safety
/// `t[0..n]`, `sa[0..m + (n >> 1)]` valid; `0 <= start <= end <= m`.
unsafe fn renumber_unique_and_nonunique_lms_suffixes_32s(
    t: *mut i32,
    sa: *mut i32,
    m: isize,
    mut f: i32,
    start: isize,
    end: isize,
) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        macro_rules! step {
            ($idx:expr) => {{
                let idx: isize = $idx;
                let p = at!(sa, idx) as u32;
                let mut s = at!(sam, p >> 1);
                if s < 0 {
                    at!(t, p) |= SAINT_MIN;
                    f += 1;
                    s = (idx as i32).wrapping_add(SAINT_MIN).wrapping_add(f);
                }
                at!(sam, p >> 1) = s.wrapping_sub(f);
            }};
        }
        let mut i = start;
        while i < end - 2 * PD - 3 {
            pfr!(sa, i + 3 * PD);
            for x in 0..4 {
                pfw!(sam, at!(sa, i + 2 * PD + x) as u32 >> 1);
            }
            for x in 0..4 {
                let q = at!(sa, i + PD + x) as u32;
                if at!(sam, q >> 1) < 0 {
                    pfw!(t, q);
                } else {
                    pfw!(sam, q >> 1);
                }
            }
            step!(i);
            step!(i + 1);
            step!(i + 2);
            step!(i + 3);
            i += 4;
        }
        while i < end {
            step!(i);
            i += 1;
        }
        f
    }
}

/// Number of unique suffixes in the block `sa[start..end]` (C `libsais_count_unique_suffixes`).
///
/// # Safety
/// `sa[0..m + (n >> 1)]` valid; `0 <= start <= end <= m`.
unsafe fn count_unique_suffixes(sa: *const i32, m: isize, start: isize, end: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let sam = sa.offset(m);
        let mut f = 0isize;
        let mut i = start;
        while i < end - PD - 3 {
            pfr!(sa, i + 2 * PD);
            for x in 0..4 {
                pfr!(sam, at!(sa, i + PD + x) as u32 >> 1);
            }
            for x in 0..4 {
                f += isize::from(at!(sam, at!(sa, i + x) as u32 >> 1) < 0);
            }
            i += 4;
        }
        while i < end {
            f += isize::from(at!(sam, at!(sa, i) as u32 >> 1) < 0);
            i += 1;
        }
        f
    }
}

/// Splits the names `sa[m + start .. m + end]` (scanned downwards) into the unique ranks, stored
/// downwards from `*l - 1`, and the non-unique names minus one, stored downwards from `*r - 1`
/// (C `libsais_compact_unique_and_nonunique_lms_suffixes_32s`). On return `*l` and `*r` are the
/// lowest stored positions.
///
/// # Safety
/// Every index read or written is valid; the `*r` output never passes the read position
/// (`*r <= m + end` with the output inside the block, or an output region past the block).
unsafe fn compact_unique_and_nonunique_lms_suffixes_32s(
    sa: *mut i32,
    m: isize,
    l: &mut isize,
    r: &mut isize,
    start: isize,
    end: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let mut li = *l - 1;
        let mut ri = *r - 1;
        macro_rules! step {
            ($idx:expr) => {{
                let p = at!(sa, $idx) as u32;
                at!(sa, li) = (p & SAINT_MAX as u32) as i32;
                li -= isize::from((p as i32) < 0);
                at!(sa, ri) = p.wrapping_sub(1) as i32;
                ri -= isize::from((p as i32) > 0);
            }};
        }
        let mut i = m + end - 1;
        while i >= m + start + 3 {
            pfr!(sa, i - PD);
            step!(i);
            step!(i - 1);
            step!(i - 2);
            step!(i - 3);
            i -= 4;
        }
        while i >= m + start {
            step!(i);
            i -= 1;
        }
        *l = li + 1;
        *r = ri + 1;
    }
}

/// C `libsais_compact_lms_suffixes_32s_omp`: renumbers the unique and non-unique LMS suffixes,
/// moves the non-unique names (minus one) to the end of `sa[0..n + fs]` and the `f` unique ranks
/// to `sa[n + fs - m ..]`; returns `f`.
///
/// # Safety
/// `t[0..n]`, `sa[0..n + fs]` valid; `sa[0..m]` sorted, distinct-marked LMS suffixes.
unsafe fn compact_lms_suffixes_32s(t: *mut i32, sa: *mut i32, n: isize, m: isize, fs: isize, par: ParRef<'_>) -> isize {
    // SAFETY: see function contract.
    unsafe {
        let f = match par {
            Some(p) => p.renumber_unique_and_nonunique(t, sa, m),
            None => renumber_unique_and_nonunique_lms_suffixes_32s(t, sa, m, 0, 0, m),
        } as isize;
        match par {
            Some(p) => p.compact_unique_and_nonunique(sa, n, m, fs),
            None => {
                let (mut l, mut r) = (m, n + fs);
                compact_unique_and_nonunique_lms_suffixes_32s(sa, m, &mut l, &mut r, 0, n >> 1);
            }
        }
        mmove(sa.offset(n + fs - m), sa.offset(m - f), f);
        f
    }
}

/// Stores the unique LMS suffixes of the block `t[start..end]` at their ranks and clears their
/// marks (C `libsais_merge_unique_lms_suffixes_32s`); `l` is the number of unique suffixes in
/// `t[0..start]`.
///
/// # Safety
/// `t[0..n]`, `sa[0..n]` valid; `sa[n - m - 1 + l ..]` holds the block's ranks (+1 slack).
unsafe fn merge_unique_lms_suffixes_32s(
    t: *mut i32,
    sa: *mut i32,
    n: isize,
    m: isize,
    l: isize,
    start: isize,
    end: isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let mut sanm = sa.offset(n - m - 1 + l);
        let mut tmp = *sanm as isize;
        sanm = sanm.add(1);
        let mut i = start;
        macro_rules! step {
            ($x:expr) => {{
                let c = at!(t, i + $x);
                if c < 0 {
                    at!(t, i + $x) = c & SAINT_MAX;
                    at!(sa, tmp) = (i + $x) as i32;
                    i += 1;
                    tmp = *sanm as isize;
                    sanm = sanm.add(1);
                }
            }};
        }
        while i < end - 6 {
            pfr!(t, i + PD);
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            i += 4;
        }
        while i < end {
            step!(0);
            i += 1;
        }
    }
}

/// Fills the empty slots of the block `sa[start..end]` with the sorted non-unique suffixes (C
/// `libsais_merge_nonunique_lms_suffixes_32s`); `l` is `f` plus the number of empty slots in
/// `sa[0..start]`.
///
/// # Safety
/// `sa[0..n]` valid; `sa[n - m - 1 + l ..]` holds the block's suffixes (+1 slack).
unsafe fn merge_nonunique_lms_suffixes_32s(sa: *mut i32, n: isize, m: isize, l: isize, start: isize, end: isize) {
    // SAFETY: see function contract.
    unsafe {
        let mut sanm = sa.offset(n - m - 1 + l);
        let mut tmp = *sanm;
        sanm = sanm.add(1);
        let mut i = start;
        while i < end {
            if at!(sa, i) == 0 {
                at!(sa, i) = tmp;
                tmp = *sanm;
                sanm = sanm.add(1);
            }
            i += 1;
        }
    }
}

/// C `libsais_merge_compacted_lms_suffixes_32s_omp`.
///
/// # Safety
/// As [`merge_unique_lms_suffixes_32s`] and [`merge_nonunique_lms_suffixes_32s`] on the whole range.
unsafe fn merge_compacted_lms_suffixes_32s(t: *mut i32, sa: *mut i32, n: isize, m: isize, f: isize, par: ParRef<'_>) {
    // SAFETY: see function contract.
    unsafe {
        match par {
            Some(p) => {
                p.merge_unique(t, sa, n, m);
                p.merge_nonunique(sa, n, m, f);
            }
            None => {
                merge_unique_lms_suffixes_32s(t, sa, n, m, 0, 0, n);
                merge_nonunique_lms_suffixes_32s(sa, n, m, f, 0, m);
            }
        }
    }
}

/// `sa[i] = sa[n - m + sa[i]]` for `i` in `start..end` (C `libsais_reconstruct_lms_suffixes`).
///
/// # Safety
/// `sa[0..n]` valid; `sa[start..end]` holds ranks into `sa[n - m .. n]`; `end <= m <= n - m`.
unsafe fn reconstruct_lms_suffixes_block(sa: *mut i32, n: isize, m: isize, start: isize, end: isize) {
    // SAFETY: see function contract.
    unsafe {
        let sanm = sa.offset(n - m);
        let mut i = start;
        while i < end - PD - 3 {
            pfw!(sa, i + 2 * PD);
            pfr!(sanm, at!(sa, i + PD));
            pfr!(sanm, at!(sa, i + PD + 1));
            pfr!(sanm, at!(sa, i + PD + 2));
            pfr!(sanm, at!(sa, i + PD + 3));
            for x in 0..4 {
                at!(sa, i + x) = at!(sanm, at!(sa, i + x));
            }
            i += 4;
        }
        while i < end {
            at!(sa, i) = at!(sanm, at!(sa, i));
            i += 1;
        }
    }
}

/// # Safety
/// `sa[0..n]` valid; `sa[0..m]` holds ranks into `sa[n - m .. n]`.
pub(crate) unsafe fn reconstruct_lms_suffixes(sa: *mut i32, n: isize, m: isize) {
    // SAFETY: see function contract.
    unsafe { reconstruct_lms_suffixes_block(sa, n, m, 0, m) }
}

/// [`reconstruct_lms_suffixes`] on `par`'s team when there is one.
///
/// # Safety
/// As [`reconstruct_lms_suffixes`].
unsafe fn reconstruct_lms(sa: *mut i32, n: isize, m: isize, par: ParRef<'_>) {
    // SAFETY: see function contract.
    unsafe {
        match par {
            Some(p) => p.reconstruct(sa, n, m),
            None => reconstruct_lms_suffixes(sa, n, m),
        }
    }
}

/// Caller must have moved the `f` unique ranks to `sa[n - m - 1 ..]` beforehand when `f > 0`.
///
/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..2k]` valid.
#[allow(clippy::too_many_arguments)]
unsafe fn reconstruct_compacted_lms_suffixes_32s_2k(
    t: *mut i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    m: isize,
    f: isize,
    buckets: *mut i32,
    par: ParRef<'_>,
) {
    // SAFETY: see function contract.
    unsafe {
        if f > 0 {
            match par {
                Some(p) => p.count_and_gather_compacted_2k(t, sa, n, k, buckets),
                None => {
                    count_and_gather_compacted_lms_suffixes_32s_2k(t, sa, n, k, buckets);
                }
            }
            reconstruct_lms(sa, n, m - f, par);
            mmove(sa.offset(n - m - 1 + f), sa, m - f);
            zero(sa, m);
            merge_compacted_lms_suffixes_32s(t, sa, n, m, f, par);
        } else {
            match par {
                Some(p) => p.count_2k_and_gather(t, sa, n, k, buckets),
                None => {
                    count_lms_suffixes_32s_2k(t, n, k, buckets);
                    gather_lms_suffixes_32s(t, sa, n);
                }
            }
            reconstruct_lms(sa, n, m, par);
        }
    }
}

/// Caller must have moved the `f` unique ranks to `sa[n - m - 1 ..]` beforehand when `f > 0`.
///
/// # Safety
/// `t[0..n]`, `sa[0..n]` valid.
unsafe fn reconstruct_compacted_lms_suffixes_32s_1k(
    t: *mut i32,
    sa: *mut i32,
    n: isize,
    m: isize,
    f: isize,
    par: ParRef<'_>,
) {
    // SAFETY: see function contract.
    unsafe {
        if f > 0 {
            gather_compacted_lms_suffixes_32s(t, sa, n);
            reconstruct_lms(sa, n, m - f, par);
            mmove(sa.offset(n - m - 1 + f), sa, m - f);
            zero(sa, m);
            merge_compacted_lms_suffixes_32s(t, sa, n, m, f, par);
        } else {
            gather_lms_suffixes_32s(t, sa, n);
            reconstruct_lms(sa, n, m, par);
        }
    }
}

// ============================================================================
// LMS placement
// ============================================================================

/// # Safety
/// `sa[0..j]` valid; `[i - l, i)` and `[m - l, m)` in bounds.
#[inline(always)]
unsafe fn place_lms_suffixes_bucket_32s(sa: *mut i32, i: isize, j: isize, l: isize, m: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        if (((j - i) as usize) | (l as usize)) < PLACE_CHUNK as usize && i - m >= PLACE_CHUNK && m >= PLACE_CHUNK {
            zero(sa.offset(j - PLACE_CHUNK), PLACE_CHUNK);
            std::ptr::copy_nonoverlapping(
                sa.offset(m - PLACE_CHUNK),
                sa.offset(i - PLACE_CHUNK),
                PLACE_CHUNK as usize,
            );
        } else {
            zero(sa.offset(i), j - i);
            mmove(sa.offset(i - l), sa.offset(m - l), l);
        }
        i - l
    }
}

/// # Safety
/// `sa[bucket_end..l]` / `sa[l - 16..l]` valid.
#[inline(always)]
unsafe fn place_lms_suffixes_gap_32s(sa: *mut i32, bucket_end: isize, l: isize, i: isize) -> isize {
    // SAFETY: see function contract.
    unsafe {
        if l - bucket_end < PLACE_CHUNK && l - PLACE_CHUNK >= i {
            zero(sa.offset(l - PLACE_CHUNK), PLACE_CHUNK);
        } else {
            zero(sa.offset(bucket_end), l - bucket_end);
        }
        bucket_end
    }
}

/// Places LMS suffixes of every symbol whose count `l = count(s)` is positive. Shared driver for
/// the interval / histogram placement variants.
///
/// # Safety
/// `sa[0..n]` valid; `count`/`end` return in-bounds values for `s in 0..k - 1`.
#[inline(always)]
unsafe fn place_lms_suffixes_driver(
    sa: *mut i32,
    n: isize,
    k: isize,
    mut m: isize,
    count: impl Fn(isize) -> isize,
    end: impl Fn(isize) -> isize,
) {
    // SAFETY: see function contract.
    unsafe {
        let mut j = n;
        let mut c = k - 2;
        while c >= 0 {
            let group_end = if c >= 63 { c - 63 } else { 0 };
            let mut mask = 0u64;
            let mut s = c;
            while s >= group_end {
                mask |= u64::from(count(s) > 0) << (c - s);
                s -= 1;
            }
            while mask != 0 {
                let s = c - mask.trailing_zeros() as isize;
                mask &= mask - 1;
                let l = count(s);
                j = place_lms_suffixes_bucket_32s(sa, end(s), j, l, m);
                m -= l;
            }
            c -= 64;
        }
        zero(sa, j);
    }
}

/// # Safety
/// `sa[0..n]`, `buckets[0..4k]` valid.
unsafe fn place_lms_suffixes_interval_32s_4k(sa: *mut i32, n: isize, k: isize, m: isize, buckets: *const i32) {
    // SAFETY: see function contract.
    unsafe {
        let bucket_end = buckets.offset(3 * k);
        place_lms_suffixes_driver(
            sa,
            n,
            k,
            m,
            |s| (at!(buckets, b2(s + 1, 1)) - at!(buckets, b2(s, 1))) as isize,
            |s| at!(bucket_end, s) as isize,
        );
    }
}

/// # Safety
/// `sa[0..n]`, `buckets[0..2k]` valid.
unsafe fn place_lms_suffixes_interval_32s_2k(sa: *mut i32, n: isize, k: isize, m: isize, buckets: *const i32) {
    // SAFETY: see function contract.
    unsafe {
        place_lms_suffixes_driver(
            sa,
            n,
            k,
            m,
            |s| (at!(buckets, b2(s + 1, 1)) - at!(buckets, b2(s, 1))) as isize,
            |s| at!(buckets, b2(s, 0)) as isize,
        );
    }
}

/// # Safety
/// `sa[0..n]`, `buckets[0..6k]` valid.
unsafe fn place_lms_suffixes_histogram_32s_6k(sa: *mut i32, n: isize, k: isize, m: isize, buckets: *const i32) {
    // SAFETY: see function contract.
    unsafe {
        let bucket_end = buckets.offset(5 * k);
        place_lms_suffixes_driver(
            sa,
            n,
            k,
            m,
            |s| at!(buckets, b4(s, 1)) as isize,
            |s| at!(bucket_end, s) as isize,
        );
    }
}

/// # Safety
/// `sa[0..n]`, `buckets[0..4k]` valid.
unsafe fn place_lms_suffixes_histogram_32s_4k(sa: *mut i32, n: isize, k: isize, m: isize, buckets: *const i32) {
    // SAFETY: see function contract.
    unsafe {
        let bucket_end = buckets.offset(3 * k);
        place_lms_suffixes_driver(
            sa,
            n,
            k,
            m,
            |s| at!(buckets, b2(s, 1)) as isize,
            |s| at!(bucket_end, s) as isize,
        );
    }
}

/// # Safety
/// `sa[0..n]`, `buckets[0..2k]` valid.
unsafe fn place_lms_suffixes_histogram_32s_2k(sa: *mut i32, n: isize, k: isize, m: isize, buckets: *const i32) {
    // SAFETY: see function contract.
    unsafe {
        place_lms_suffixes_driver(
            sa,
            n,
            k,
            m,
            |s| at!(buckets, b2(s, 1)) as isize,
            |s| at!(buckets, b2(s, 0)) as isize,
        );
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..m]` (sorted LMS suffixes) and `buckets[0..k]` (bucket ends) valid.
unsafe fn place_lms_suffixes_interval_32s_1k(
    t: *const i32,
    sa: *mut i32,
    k: isize,
    m: isize,
    buckets: *const i32,
) {
    // SAFETY: see function contract.
    unsafe {
        let mut c = (k - 1) as i32;
        let mut l = at!(buckets, c) as isize;
        let mut i = m - 1;
        macro_rules! step {
            ($idx:expr) => {{
                let idx: isize = $idx;
                let p = at!(sa, idx);
                if at!(t, p) != c {
                    c = at!(t, p);
                    l = place_lms_suffixes_gap_32s(sa, at!(buckets, c) as isize, l, idx);
                }
                l -= 1;
                at!(sa, l) = p;
            }};
        }
        while i >= PD + 3 {
            pfr!(sa, i - 2 * PD);
            pfr!(t, at!(sa, i - PD));
            pfr!(t, at!(sa, i - PD - 1));
            pfr!(t, at!(sa, i - PD - 2));
            pfr!(t, at!(sa, i - PD - 3));
            step!(i);
            step!(i - 1);
            step!(i - 2);
            step!(i - 3);
            i -= 4;
        }
        while i >= 0 {
            step!(i);
            i -= 1;
        }
        zero(sa, l);
    }
}

// ============================================================================
// Final induced sorting
// ============================================================================

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `induction_bucket[0..k]` valid.
unsafe fn final_sorting_scan_left_to_right_32s(t: *const i32, sa: *mut i32, induction_bucket: *mut i32, n: isize) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        macro_rules! step {
            ($idx:expr) => {{
                let idx: isize = $idx;
                let mut p = at!(sa, idx);
                at!(sa, idx) = p ^ SAINT_MIN;
                if p > 0 {
                    p -= 1;
                    let c = at!(t, p);
                    let dst = at!(ib, c);
                    at!(ib, c) = dst + 1;
                    at!(sa, dst) = p | sbit(at!(t, p - i32::from(p > 0)) < c);
                }
            }};
        }
        let mut i = 0isize;
        while i < n - 2 * PD - 3 {
            pfw!(sa, i + 3 * PD);
            for x in 0..4 {
                let s = at!(sa, i + 2 * PD + x);
                let ts = if s > 0 { s } else { 1 };
                pfr!(t, ts - 1);
            }
            for x in 0..4 {
                let s = at!(sa, i + PD + x);
                let ts = if s > 0 { s } else { 2 };
                pfw!(ib, at!(t, ts - 1));
                pfr!(t, ts - 2);
            }
            step!(i);
            step!(i + 1);
            step!(i + 2);
            step!(i + 3);
            i += 4;
        }
        while i < n {
            step!(i);
            i += 1;
        }
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `induction_bucket[0..k]` valid.
unsafe fn final_sorting_scan_right_to_left_32s(t: *const i32, sa: *mut i32, induction_bucket: *mut i32, n: isize) {
    // SAFETY: see function contract.
    unsafe {
        let ib = induction_bucket;
        macro_rules! step {
            ($idx:expr) => {{
                let idx: isize = $idx;
                let mut p = at!(sa, idx);
                if p > 0 {
                    p -= 1;
                    let c = at!(t, p);
                    let dst = at!(ib, c) - 1;
                    at!(ib, c) = dst;
                    at!(sa, dst) = p | sbit(at!(t, p - i32::from(p > 0)) > c);
                } else {
                    at!(sa, idx) = p & SAINT_MAX;
                }
            }};
        }
        let mut i = n - 1;
        while i >= 2 * PD + 3 {
            pfw!(sa, i - 3 * PD);
            for x in 0..4 {
                let s = at!(sa, i - 2 * PD - x);
                let ts = if s > 0 { s } else { 1 };
                pfr!(t, ts - 1);
            }
            for x in 0..4 {
                let s = at!(sa, i - PD - x);
                let ts = if s > 0 { s } else { 2 };
                pfw!(ib, at!(t, ts - 1));
                pfr!(t, ts - 2);
            }
            step!(i);
            step!(i - 1);
            step!(i - 2);
            step!(i - 3);
            i -= 4;
        }
        while i >= 0 {
            step!(i);
            i -= 1;
        }
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `induction_bucket[0..k]` valid; `n >= 2`.
unsafe fn final_sorting_scan_left_to_right_32s_omp(
    t: *const i32,
    sa: *mut i32,
    n: isize,
    induction_bucket: *mut i32,
) {
    // SAFETY: see function contract.
    unsafe {
        let c = at!(t, n - 1);
        let dst = at!(induction_bucket, c);
        at!(induction_bucket, c) = dst + 1;
        at!(sa, dst) = ((n - 1) as i32) | sbit(at!(t, n - 2) < c);
        final_sorting_scan_left_to_right_32s(t, sa, induction_bucket, n);
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..6k]` valid.
unsafe fn induce_final_order_32s_6k(t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        final_sorting_scan_left_to_right_32s_omp(t, sa, n, buckets.offset(4 * k));
        final_sorting_scan_right_to_left_32s(t, sa, buckets.offset(5 * k), n);
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..4k]` valid.
unsafe fn induce_final_order_32s_4k(t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        final_sorting_scan_left_to_right_32s_omp(t, sa, n, buckets.offset(2 * k));
        final_sorting_scan_right_to_left_32s(t, sa, buckets.offset(3 * k), n);
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..2k]` valid.
unsafe fn induce_final_order_32s_2k(t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        final_sorting_scan_left_to_right_32s_omp(t, sa, n, buckets.offset(k));
        final_sorting_scan_right_to_left_32s(t, sa, buckets, n);
    }
}

/// # Safety
/// `t[0..n]`, `sa[0..n]`, `buckets[0..k]` valid.
unsafe fn induce_final_order_32s_1k(t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
    // SAFETY: see function contract.
    unsafe {
        count_suffixes_32s(t, n, k, buckets);
        initialize_buckets_start_32s_1k(k, buckets);
        final_sorting_scan_left_to_right_32s_omp(t, sa, n, buckets);

        count_suffixes_32s(t, n, k, buckets);
        initialize_buckets_end_32s_1k(k, buckets);
        final_sorting_scan_right_to_left_32s(t, sa, buckets, n);
    }
}

// ============================================================================
// Recursion driver
// ============================================================================

/// Selects the bucket array location for a `mult * k` layout (C `libsais_align_up` logic).
#[inline(always)]
fn choose_buckets(sa: *mut i32, n: isize, k: isize, fs: isize, mult: isize, local_buffer: *mut i32) -> *mut i32 {
    if LOCAL_BUFFER_SIZE > fs {
        return local_buffer;
    }
    let alignment = if (fs - 1024) / k >= mult { 1024 } else { 16 };
    if (fs - alignment) / k >= mult {
        align_up(sa.wrapping_offset(n + fs - mult * k - alignment), alignment)
    } else {
        sa.wrapping_offset(n + fs - mult * k)
    }
}

/// Recurses on the compacted reduced string and moves the `f` unique ranks next to `sa[n - m - 1]`.
///
/// # Safety
/// Layout invariants of `libsais_main_32s_recursion` after `compact_lms_suffixes_32s`.
#[allow(clippy::too_many_arguments)]
unsafe fn recurse_compacted(
    sa: *mut i32,
    n: isize,
    m: isize,
    names: isize,
    fs: isize,
    f: isize,
    local_buffer: *mut i32,
    par: ParRef<'_>,
) {
    // SAFETY: see function contract.
    unsafe {
        main_32s_recursion(sa.offset(n + fs - m + f), sa, m - f, names - f, fs + n - 2 * m + f, local_buffer, par);
        if f > 0 {
            mmove(sa.offset(n - m - 1), sa.offset(n + fs - m), f);
        }
    }
}

/// # Safety
/// `t[0..n]` valid (may live inside `sa`'s allocation, past `sa[n + fs]`), `sa[0..n + fs]` valid,
/// `t` values in `0..k`, `n >= 2`, `local_buffer[-LOCAL_BUFFER_SIZE..LOCAL_BUFFER_SIZE]` valid.
unsafe fn main_32s_recursion(
    t: *mut i32,
    sa: *mut i32,
    n: isize,
    k: isize,
    fs: isize,
    local_buffer: *mut i32,
    par: ParRef<'_>,
) {
    // SAFETY: see function contract.
    unsafe {
        let fs = fs.min(SAINT_MAX as isize - n);

        if k > 0 && (fs / k >= 6 || LOCAL_BUFFER_SIZE / k >= 6) {
            let buckets = choose_buckets(sa, n, k, fs, 6, local_buffer);
            let m = count_and_gather_32s_4k(t, sa, n, k, buckets, par);
            if m > 1 {
                zero(sa, n - m);
                let first_lms_suffix = at!(sa, n - m) as isize;
                let left_suffixes_count =
                    initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(t, k, buckets, first_lms_suffix);
                radix_sort_lms_suffixes_32s_6k(t, sa, buckets.offset(4 * k), n - m + 1, m - 1);
                if n / 8192 < k {
                    radix_sort_set_markers_32s_6k(sa, buckets.offset(4 * k), 0, k - 1);
                }
                initialize_buckets_for_partial_sorting_32s_6k(t, k, buckets, first_lms_suffix, left_suffixes_count);
                induce_partial_order_32s_6k(t, sa, n, k, buckets, first_lms_suffix, left_suffixes_count, par);

                let names = if n / 8192 < k {
                    renumber_and_mark_distinct_lms_suffixes_32s_4k(sa, n, m, par)
                } else {
                    renumber_and_gather_lms_suffixes(sa, n, m, fs, par_resolve(par))
                };
                if names < m {
                    let f = if n / 8192 < k { compact_lms_suffixes_32s(t, sa, n, m, fs, par) } else { 0 };
                    recurse_compacted(sa, n, m, names, fs, f, local_buffer, par);
                    reconstruct_compacted_lms_suffixes_32s_2k(t, sa, n, k, m, f, buckets, par);
                } else {
                    count_lms_suffixes_32s_2k(t, n, k, buckets);
                }
                initialize_buckets_start_and_end_32s_4k(k, buckets);
                place_lms_suffixes_histogram_32s_4k(sa, n, k, m, buckets);
                induce_final_order_32s_4k(t, sa, n, k, buckets);
            } else {
                at!(sa, 0) = at!(sa, n - 1);
                initialize_buckets_start_and_end_32s_6k(k, buckets);
                place_lms_suffixes_histogram_32s_6k(sa, n, k, m, buckets);
                induce_final_order_32s_6k(t, sa, n, k, buckets);
            }
            return;
        }

        if k > 0 && n <= SAINT_MAX as isize / 2 && (fs / k >= 4 || LOCAL_BUFFER_SIZE / k >= 4) {
            let buckets = choose_buckets(sa, n, k, fs, 4, local_buffer);
            let m = count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets);
            if m > 1 {
                initialize_buckets_for_radix_and_partial_sorting_32s_4k(t, k, buckets, at!(sa, n - m) as isize);
                radix_sort_lms_suffixes_32s_2k(t, sa, buckets.offset(1), n - m + 1, m - 1);
                radix_sort_set_markers_32s_4k(sa, buckets.offset(1), 0, k - 1);
                place_lms_suffixes_interval_32s_4k(sa, n, k, m - 1, buckets);
                induce_partial_order_32s_4k(t, sa, n, k, buckets, par);

                let names = renumber_and_mark_distinct_lms_suffixes_32s_4k(sa, n, m, par);
                if names < m {
                    let f = compact_lms_suffixes_32s(t, sa, n, m, fs, par);
                    recurse_compacted(sa, n, m, names, fs, f, local_buffer, par);
                    reconstruct_compacted_lms_suffixes_32s_2k(t, sa, n, k, m, f, buckets, par);
                } else {
                    count_lms_suffixes_32s_2k(t, n, k, buckets);
                }
            } else {
                at!(sa, 0) = at!(sa, n - 1);
            }
            initialize_buckets_start_and_end_32s_4k(k, buckets);
            place_lms_suffixes_histogram_32s_4k(sa, n, k, m, buckets);
            induce_final_order_32s_4k(t, sa, n, k, buckets);
            return;
        }

        if k > 0 && (fs / k >= 2 || LOCAL_BUFFER_SIZE / k >= 2) {
            let buckets = choose_buckets(sa, n, k, fs, 2, local_buffer);
            let m = count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets);
            if m > 1 {
                initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(t, k, buckets, at!(sa, n - m) as isize);
                radix_sort_lms_suffixes_32s_2k(t, sa, buckets.offset(1), n - m + 1, m - 1);
                place_lms_suffixes_interval_32s_2k(sa, n, k, m - 1, buckets);
                initialize_buckets_start_and_end_32s_2k(k, buckets);
                induce_partial_order_32s_2k(t, sa, n, k, buckets);

                let names = renumber_and_mark_distinct_lms_suffixes_32s_1k(t, sa, n, m, par);
                if names < m {
                    let f = compact_lms_suffixes_32s(t, sa, n, m, fs, par);
                    recurse_compacted(sa, n, m, names, fs, f, local_buffer, par);
                    reconstruct_compacted_lms_suffixes_32s_2k(t, sa, n, k, m, f, buckets, par);
                } else {
                    count_lms_suffixes_32s_2k(t, n, k, buckets);
                }
            } else {
                at!(sa, 0) = at!(sa, n - 1);
            }
            initialize_buckets_end_32s_2k(k, buckets);
            place_lms_suffixes_histogram_32s_2k(sa, n, k, m, buckets);
            initialize_buckets_start_and_end_32s_2k(k, buckets);
            induce_final_order_32s_2k(t, sa, n, k, buckets);
            return;
        }

        // 1k: buckets either in free space or in a separately allocated `k`-entry buffer.
        let in_place = fs >= k;
        let mut buffer: Vec<i32> = if in_place { Vec::new() } else { vec![0; k as usize] };
        let alignment = if fs - 1024 >= k { 1024 } else { 16 };
        let mut buckets = if fs - alignment >= k {
            align_up(sa.offset(n + fs - k - alignment), alignment)
        } else if in_place {
            sa.offset(n + fs - k)
        } else {
            buffer.as_mut_ptr()
        };

        zero(sa, n);
        count_suffixes_32s(t, n, k, buckets);
        initialize_buckets_end_32s_1k(k, buckets);

        let m = radix_sort_lms_suffixes_32s_1k(t, sa, n, buckets);
        if m > 1 {
            induce_partial_order_32s_1k(t, sa, n, k, buckets);

            let names = renumber_and_mark_distinct_lms_suffixes_32s_1k(t, sa, n, m, par);
            if names < m {
                if !in_place {
                    // Release the side buffer before recursing (peak-memory parity with C).
                    buffer.clear();
                    buffer.shrink_to_fit();
                }
                let f = compact_lms_suffixes_32s(t, sa, n, m, fs, par);
                recurse_compacted(sa, n, m, names, fs, f, local_buffer, par);
                reconstruct_compacted_lms_suffixes_32s_1k(t, sa, n, m, f, par);
                if !in_place {
                    buffer.resize(k as usize, 0);
                    buckets = buffer.as_mut_ptr();
                }
            }

            count_suffixes_32s(t, n, k, buckets);
            initialize_buckets_end_32s_1k(k, buckets);
            place_lms_suffixes_interval_32s_1k(t, sa, k, m, buckets);
        }

        induce_final_order_32s_1k(t, sa, n, k, buckets);
    }
}

/// Computes the suffix array of the integer string `t[0..n]` over alphabet `0..k` into `sa[0..n]`,
/// using `sa[n..n + fs]` as extra free space. `t` is temporarily modified but restored on return.
///
/// # Safety
/// `t[0..n]` and `sa[0..n + fs]` valid (`t` may alias `sa`'s allocation past `sa + n + fs`);
/// every `t[i]` in `0..k`; `n >= 2`.
pub(crate) unsafe fn main_32s_entry(t: *mut i32, sa: *mut i32, n: isize, k: isize, fs: isize) {
    let mut local_buffer = [0i32; 2 * LOCAL_BUFFER_SIZE as usize];
    // SAFETY: `local_buffer.as_mut_ptr() + LOCAL_BUFFER_SIZE` has `LOCAL_BUFFER_SIZE` valid entries
    // on both sides; remaining requirements are forwarded from this function's contract.
    unsafe {
        main_32s_recursion(t, sa, n, k, fs, local_buffer.as_mut_ptr().offset(LOCAL_BUFFER_SIZE), None);
    }
}

/// [`main_32s_entry`] with the inducing scans of every recursion level run on `par`'s team.
///
/// # Safety
/// Same contract as [`main_32s_entry`].
pub(crate) unsafe fn main_32s_entry_par(t: *mut i32, sa: *mut i32, n: isize, k: isize, fs: isize, par: &Par32<'_, '_>) {
    let mut local_buffer = [0i32; 2 * LOCAL_BUFFER_SIZE as usize];
    // SAFETY: as in `main_32s_entry`.
    unsafe {
        main_32s_recursion(t, sa, n, k, fs, local_buffer.as_mut_ptr().offset(LOCAL_BUFFER_SIZE), Some(par));
    }
}
