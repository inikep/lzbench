//! High-performance pure-Rust SA-IS Suffix Array & Burrows-Wheeler Transform engine.
//!
//! Faithful port of the single-threaded 8-bit SA-IS driver of Ilya Grebnov's `libsais`
//! (v2.12.3): AVX2 64-position suffix classification, 4-way unrolled 64-ahead prefetched
//! induction scans (write-intent `prefetchw`), sign-bit LMS substring grouping (zero string
//! comparisons), direct resolution of tied LMS groups, the in-place 32-bit recursion of the
//! internal `sais32` module, and fused BWT/aux output.

use crate::sysmon::Span;
use crate::{Context, Error, sais32};

pub(crate) const ALPHABET_SIZE: usize = 256;
const SAINT_MIN: i32 = i32::MIN;
const SAINT_MAX: i32 = i32::MAX;
pub(crate) const PREFETCH_DIST: usize = 64;

#[inline(always)]
pub(crate) const fn b2(c: usize, s: usize) -> usize {
    (c << 1) + s
}

#[inline(always)]
pub(crate) const fn b4(c: usize, s: usize) -> usize {
    (c << 2) + s
}

#[inline(always)]
pub(crate) fn prefetch_r<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint instruction on x86_64.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Write-intent prefetch (`prefetchw` where available, like C `__builtin_prefetch(p, 1, 3)`).
#[inline(always)]
pub(crate) fn prefetch_w<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint instruction on x86_64.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_ET0 }>(ptr as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// `true` when the AVX2 suffix classification kernels can run on this CPU.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2_classify() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("popcnt")
        && std::is_x86_feature_detected!("bmi1")
}

/// Counts (SS, LS, SL, LL) symbol buckets and gathers all LMS suffix positions into `sa[n - m .. n]`.
#[inline(never)]
pub(crate) fn count_and_gather_lms_suffixes_8u(t: &[u8], sa: &mut [i32], buckets: &mut [i32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if t.len() >= 2 && has_avx2_classify() {
        // SAFETY: AVX2, POPCNT and BMI1 support was verified at runtime.
        return unsafe { crate::classify::count_and_gather_lms_suffixes_8u_avx2(t, sa, buckets) };
    }
    count_and_gather_lms_suffixes_8u_scalar(t, sa, buckets)
}

/// Re-gathers all LMS positions into `sa[n - m .. n]` without touching `sa[0..protect]`.
#[inline(never)]
pub(crate) fn gather_lms_suffixes_8u(t: &[u8], sa: &mut [i32], protect: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if t.len() >= 2 && has_avx2_classify() {
        // SAFETY: AVX2, POPCNT and BMI1 support was verified at runtime.
        return unsafe { crate::classify::gather_lms_suffixes_8u_avx2(t, sa, protect) };
    }
    let _ = protect;
    gather_lms_suffixes_8u_scalar(t, sa)
}

/// Scalar fallback of [`count_and_gather_lms_suffixes_8u`].
fn count_and_gather_lms_suffixes_8u_scalar(t: &[u8], sa: &mut [i32], buckets: &mut [i32]) -> usize {
    buckets[..4 * ALPHABET_SIZE].fill(0);
    let n = t.len();
    if n == 0 {
        return 0;
    }

    let mut m = n - 1;
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let bptr = buckets.as_mut_ptr();

    let mut c0 = t[m] as i32;
    let mut f0 = 1usize; // T[n - 1] > $ (sentinel), so suffix n - 1 is L-type
    let mut i = m as isize - 1;

    // 4-way unrolled scan with 256-byte read-ahead prefetch
    while i >= 3 {
        let iu = i as usize;
        if iu >= 256 {
            prefetch_r(tptr.wrapping_add(iu - 256));
        }
        // SAFETY: `iu >= 3` and `m < n`; `c0/c1` in `0..256`, `f0/f1` in `0..=1`, `b4(c, s) < 1024`.
        unsafe {
            let c1 = *tptr.add(iu) as i32;
            let f1 = usize::from(c1 > c0 - (f0 as i32));
            *saptr.add(m) = (iu + 1) as i32;
            m -= f1 & !f0;
            *bptr.add(b4(c0 as usize, f0 + f0 + f1)) += 1;

            c0 = *tptr.add(iu - 1) as i32;
            f0 = usize::from(c0 > c1 - (f1 as i32));
            *saptr.add(m) = iu as i32;
            m -= f0 & !f1;
            *bptr.add(b4(c1 as usize, f1 + f1 + f0)) += 1;

            let c1 = *tptr.add(iu - 2) as i32;
            let f1 = usize::from(c1 > c0 - (f0 as i32));
            *saptr.add(m) = (iu - 1) as i32;
            m -= f1 & !f0;
            *bptr.add(b4(c0 as usize, f0 + f0 + f1)) += 1;

            c0 = *tptr.add(iu - 3) as i32;
            f0 = usize::from(c0 > c1 - (f1 as i32));
            *saptr.add(m) = (iu - 2) as i32;
            m -= f0 & !f1;
            *bptr.add(b4(c1 as usize, f1 + f1 + f0)) += 1;
        }
        i -= 4;
    }

    while i >= 0 {
        let iu = i as usize;
        let c1 = c0;
        c0 = t[iu] as i32;
        let f1 = f0;
        f0 = usize::from(c0 > c1 - (f1 as i32));
        sa[m] = (iu + 1) as i32;
        m -= f0 & !f1;
        buckets[b4(c1 as usize, f1 + f1 + f0)] += 1;
        i -= 1;
    }

    // Sentinel before index 0: c1 = -1 -> f1 = 0
    buckets[b4(c0 as usize, f0 + f0)] += 1;
    (n - 1) - m
}

/// Re-gathers all LMS suffix positions into `sa[n - m .. n]` after recursion.
#[inline(never)]
fn gather_lms_suffixes_8u_scalar(t: &[u8], sa: &mut [i32]) -> usize {
    let n = t.len();
    if n < 2 {
        return 0;
    }
    let mut m = n - 1;
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let mut c0 = t[m] as i32;
    let mut f0 = 1usize;
    let mut i = m as isize - 1;

    while i >= 3 {
        let iu = i as usize;
        if iu >= 256 {
            prefetch_r(tptr.wrapping_add(iu - 256));
        }
        // SAFETY: `iu >= 3`, `m < n`.
        unsafe {
            let c1 = *tptr.add(iu) as i32;
            let f1 = usize::from(c1 > c0 - (f0 as i32));
            *saptr.add(m) = (iu + 1) as i32;
            m -= f1 & !f0;

            c0 = *tptr.add(iu - 1) as i32;
            f0 = usize::from(c0 > c1 - (f1 as i32));
            *saptr.add(m) = iu as i32;
            m -= f0 & !f1;

            let c1 = *tptr.add(iu - 2) as i32;
            let f1 = usize::from(c1 > c0 - (f0 as i32));
            *saptr.add(m) = (iu - 1) as i32;
            m -= f1 & !f0;

            c0 = *tptr.add(iu - 3) as i32;
            f0 = usize::from(c0 > c1 - (f1 as i32));
            *saptr.add(m) = (iu - 2) as i32;
            m -= f0 & !f1;
        }
        i -= 4;
    }

    while i >= 0 {
        let iu = i as usize;
        let c1 = c0;
        c0 = t[iu] as i32;
        let f1 = f0;
        f0 = usize::from(c0 > c1 - (f1 as i32));
        sa[m] = (iu + 1) as i32;
        m -= f0 & !f1;
        i -= 1;
    }

    (n - 1) - m
}

pub(crate) fn initialize_buckets_start_and_end_8u(
    buckets: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
) -> usize {
    let mut k = 0usize;
    let mut sum = 0i32;
    if let Some(f) = freq {
        for j in 0..ALPHABET_SIZE {
            let i = b4(j, 0);
            let total = buckets[i] + buckets[i + 1] + buckets[i + 2] + buckets[i + 3];
            buckets[6 * ALPHABET_SIZE + j] = sum;
            sum += total;
            buckets[7 * ALPHABET_SIZE + j] = sum;
            f[j] = total;
            if total > 0 {
                k = j + 1;
            }
        }
    } else {
        for j in 0..ALPHABET_SIZE {
            let i = b4(j, 0);
            let total = buckets[i] + buckets[i + 1] + buckets[i + 2] + buckets[i + 3];
            buckets[6 * ALPHABET_SIZE + j] = sum;
            sum += total;
            buckets[7 * ALPHABET_SIZE + j] = sum;
            if total > 0 {
                k = j + 1;
            }
        }
    }
    k
}

pub(crate) fn initialize_buckets_for_lms_radix_sort_8u(
    t: &[u8],
    buckets: &mut [i32],
    first_lms_suffix: usize,
) -> usize {
    let mut f0 = 0usize;
    let mut c0 = t[first_lms_suffix] as i32;
    let mut idx = first_lms_suffix;
    while idx > 0 {
        idx -= 1;
        let c1 = c0;
        c0 = t[idx] as i32;
        let f1 = f0;
        f0 = usize::from(c0 > c1 - (f1 as i32));
        buckets[b4(c1 as usize, f1 + f1 + f0)] -= 1;
    }
    buckets[b4(c0 as usize, f0 + f0)] -= 1;

    let mut sum = 0i32;
    for c in 0..ALPHABET_SIZE {
        let i = b4(c, 0);
        let j = 4 * ALPHABET_SIZE + b2(c, 0);
        buckets[j + 1] = sum;
        sum += buckets[i + 1] + buckets[i + 3];
        buckets[j] = sum;
    }
    sum as usize
}

#[inline(never)]
pub(crate) fn radix_sort_lms_suffixes_8u(t: &[u8], sa: &mut [i32], buckets: &mut [i32], start: usize, count: usize) {
    if count == 0 {
        return;
    }
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let ind = unsafe { buckets.as_mut_ptr().add(4 * ALPHABET_SIZE) };

    let mut i = (start + count) as isize - 1;
    let limit = (start + PREFETCH_DIST + 3) as isize;
    while i >= limit {
        let iu = i as usize;
        // SAFETY: `iu >= start + PREFETCH_DIST + 3`, all `SA` entries are valid indices `< n`.
        unsafe {
            prefetch_r(saptr.add(iu - 2 * PREFETCH_DIST));
            prefetch_r(tptr.add(*saptr.add(iu - PREFETCH_DIST) as usize));
            prefetch_r(tptr.add(*saptr.add(iu - PREFETCH_DIST - 1) as usize));
            prefetch_r(tptr.add(*saptr.add(iu - PREFETCH_DIST - 2) as usize));
            prefetch_r(tptr.add(*saptr.add(iu - PREFETCH_DIST - 3) as usize));

            for k in 0..4 {
                let p = *saptr.add(iu - k);
                let b = ind.add(b2(*tptr.add(p as usize) as usize, 0));
                *b -= 1;
                *saptr.add(*b as usize) = p;
            }
        }
        i -= 4;
    }
    while i >= start as isize {
        let iu = i as usize;
        // SAFETY: `iu` in `start..start+count`, `p < n`.
        unsafe {
            let p = *saptr.add(iu);
            let b = ind.add(b2(*tptr.add(p as usize) as usize, 0));
            *b -= 1;
            *saptr.add(*b as usize) = p;
        }
        i -= 1;
    }
}

pub(crate) fn initialize_buckets_for_partial_sorting_8u(
    t: &[u8],
    buckets: &mut [i32],
    first_lms_suffix: usize,
    left_suffixes_count: usize,
) {
    buckets[b4(t[first_lms_suffix] as usize, 1)] += 1;
    let mut sum0 = (left_suffixes_count + 1) as i32;
    let mut sum1 = 0i32;
    for c in 0..ALPHABET_SIZE {
        let i = b4(c, 0);
        let j = b2(c, 0);
        buckets[4 * ALPHABET_SIZE + j] = sum0;
        sum0 += buckets[i] + buckets[i + 2];
        sum1 += buckets[i + 1];
        buckets[j] = sum0;
        buckets[j + 1] = sum1;
    }
}

#[inline(never)]
fn induce_partial_order_8u(
    t: &[u8],
    sa: &mut [i32],
    n: usize,
    buckets: &mut [i32],
    first_lms_suffix: usize,
    left_suffixes_count: usize,
) {
    buckets[2 * ALPHABET_SIZE..4 * ALPHABET_SIZE].fill(0);

    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let bptr = buckets.as_mut_ptr();
    // SAFETY: `buckets` has length `8 * ALPHABET_SIZE`.
    let ind_l = unsafe { bptr.add(4 * ALPHABET_SIZE) };
    let dist = unsafe { bptr.add(2 * ALPHABET_SIZE) };

    // Seed suffix `n - 1`
    let mut d = 1i32;
    let v_last = b2(t[n - 1] as usize, usize::from(t[n - 2] >= t[n - 1]));
    // SAFETY: `v_last < 512`, `ind_l[v_last] < n`.
    unsafe {
        let dst = *ind_l.add(v_last) as usize;
        *ind_l.add(v_last) = (dst + 1) as i32;
        *saptr.add(dst) = ((n - 1) as i32) | SAINT_MIN;
        *dist.add(v_last) = d;
    }

    // 1. Left-to-right L-type scan over `0..left_suffixes_count`
    let mut i = 0usize;
    let fast_end = left_suffixes_count.saturating_sub(PREFETCH_DIST + 3);
    while i < fast_end {
        // SAFETY: `i + PREFETCH_DIST + 3 < left_suffixes_count <= n`; all `p >= 2` (suffixes before `first_lms_suffix` were excluded).
        unsafe {
            // Prefetch addresses use wrapping arithmetic: hints never fault.
            prefetch_r(saptr.wrapping_add(i + 2 * PREFETCH_DIST));
            for k in 0..4 {
                let s = (*saptr.add(i + PREFETCH_DIST + k) & SAINT_MAX) as usize;
                prefetch_r(tptr.wrapping_add(s).wrapping_sub(1));
                prefetch_r(tptr.wrapping_add(s).wrapping_sub(2));
            }
            for k in 0..4 {
                let raw = *saptr.add(i + k);
                d += i32::from(raw < 0);
                let p = (raw & SAINT_MAX) as usize;
                let c1 = *tptr.add(p - 1);
                let c2 = *tptr.add(p - 2);
                let v = b2(c1 as usize, usize::from(c2 >= c1));
                let mark = (u32::from(*dist.add(v) != d) << 31) as i32;
                *dist.add(v) = d;
                let dst = *ind_l.add(v) as usize;
                *ind_l.add(v) = (dst + 1) as i32;
                *saptr.add(dst) = ((p - 1) as i32) | mark;
            }
        }
        i += 4;
    }
    while i < left_suffixes_count {
        // SAFETY: `i < left_suffixes_count`, `p >= 2`.
        unsafe {
            let raw = *saptr.add(i);
            d += i32::from(raw < 0);
            let p = (raw & SAINT_MAX) as usize;
            let c1 = *tptr.add(p - 1);
            let c2 = *tptr.add(p - 2);
            let v = b2(c1 as usize, usize::from(c2 >= c1));
            let mark = (u32::from(*dist.add(v) != d) << 31) as i32;
            *dist.add(v) = d;
            let dst = *ind_l.add(v) as usize;
            *ind_l.add(v) = (dst + 1) as i32;
            *saptr.add(dst) = ((p - 1) as i32) | mark;
        }
        i += 1;
    }

    // 2. Shift group markers right-to-left inside each S-bucket
    for c_idx in (1..ALPHABET_SIZE).rev() {
        let c = b2(c_idx, 0);
        let hi = buckets[4 * ALPHABET_SIZE + c] as isize - 1;
        let lo = buckets[c - b2(1, 0)] as isize;
        assert!(lo >= 0 && hi < n as isize);
        let mut s = SAINT_MIN;
        let mut idx = hi;
        // SAFETY: `lo..=hi` lies inside `sa[0..n]` (checked above).
        unsafe {
            while idx >= lo + 3 {
                prefetch_w(saptr.wrapping_offset(idx - PREFETCH_DIST as isize));
                for k in 0..4 {
                    let q = saptr.offset(idx - k);
                    let p = *q;
                    *q = p ^ ((p ^ s) & SAINT_MIN);
                    s = p;
                }
                idx -= 4;
            }
            while idx >= lo {
                let q = saptr.offset(idx);
                let p = *q;
                *q = p ^ ((p ^ s) & SAINT_MIN);
                s = p;
                idx -= 1;
            }
        }
    }

    // 3. Right-to-left S-type scan over `(left_suffixes_count + 1) .. (n - first_lms_suffix)`
    let scan_start = left_suffixes_count + 1;
    let scan_end = n - first_lms_suffix;
    if scan_end <= scan_start {
        return;
    }

    let mut idx = scan_end as isize - 1;
    let fast_lo = (scan_start + PREFETCH_DIST + 3) as isize;
    while idx >= fast_lo {
        let iu = idx as usize;
        // SAFETY: `iu >= scan_start + PREFETCH_DIST + 3`, `p >= 2` (or `p == 1` only if `first_lms_suffix == 0`, impossible for LMS).
        unsafe {
            // Prefetch addresses use wrapping arithmetic: hints never fault.
            prefetch_r(saptr.wrapping_add(iu).wrapping_sub(2 * PREFETCH_DIST));
            for k in 0..4 {
                let s = (*saptr.add(iu - PREFETCH_DIST - k) & SAINT_MAX) as usize;
                prefetch_r(tptr.wrapping_add(s).wrapping_sub(1));
                prefetch_r(tptr.wrapping_add(s).wrapping_sub(2));
            }
            for k in 0..4 {
                let raw = *saptr.add(iu - k);
                d += i32::from(raw < 0);
                let p = (raw & SAINT_MAX) as usize;
                let c1 = *tptr.add(p - 1);
                let c2 = *tptr.add(p - 2);
                let v = b2(c1 as usize, usize::from(c2 > c1));
                let mark = (u32::from(*dist.add(v) != d) << 31) as i32;
                *dist.add(v) = d;
                let dst = (*bptr.add(v) - 1) as usize;
                *bptr.add(v) = dst as i32;
                *saptr.add(dst) = ((p - 1) as i32) | mark;
            }
        }
        idx -= 4;
    }
    while idx >= scan_start as isize {
        let iu = idx as usize;
        // SAFETY: `iu` in `scan_start..scan_end`, `p >= 2`.
        unsafe {
            let raw = *saptr.add(iu);
            d += i32::from(raw < 0);
            let p = (raw & SAINT_MAX) as usize;
            let c1 = *tptr.add(p - 1);
            let c2 = *tptr.add(p - 2);
            let v = b2(c1 as usize, usize::from(c2 > c1));
            let mark = (u32::from(*dist.add(v) != d) << 31) as i32;
            *dist.add(v) = d;
            let dst = (*bptr.add(v) - 1) as usize;
            *bptr.add(v) = dst as i32;
            *saptr.add(dst) = ((p - 1) as i32) | mark;
        }
        idx -= 1;
    }
}

pub(crate) fn place_lms_suffixes_interval_8u(sa: &mut [i32], n: usize, mut m: usize, buckets: &[i32]) {
    let bucket_end = &buckets[7 * ALPHABET_SIZE..8 * ALPHABET_SIZE];
    let mut j = n;
    for c in (0..ALPHABET_SIZE - 1).rev() {
        let l = (buckets[b2(c + 1, 1)] - buckets[b2(c, 1)]) as usize;
        if l > 0 {
            let i = bucket_end[c] as usize;
            if j > i {
                sa[i..j].fill(0);
            }
            m -= l;
            j = i - l;
            sa.copy_within(m..m + l, j);
        }
    }
    sa[..j].fill(0);
}

#[inline(never)]
fn induce_final_sa_8u(t: &[u8], sa: &mut [i32], n: usize, buckets: &mut [i32]) {
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let bptr = buckets.as_mut_ptr();

    // 1. Left-to-right L-type induction using `bucket_start` (`buckets[6*256..]`)
    // SAFETY: `buckets` has length `8 * 256`, `n >= 2`.
    unsafe {
        let ind = bptr.add(6 * ALPHABET_SIZE);
        let c_last = *tptr.add(n - 1) as usize;
        let mark = (u32::from(*tptr.add(n - 2) < *tptr.add(n - 1)) << 31) as i32;
        let dst = *ind.add(c_last) as usize;
        *ind.add(c_last) = (dst + 1) as i32;
        *saptr.add(dst) = ((n - 1) as i32) | mark;

        let mut i = 0usize;
        let fast_end = n.saturating_sub(PREFETCH_DIST + 3);
        while i < fast_end {
            if i + 2 * PREFETCH_DIST < n {
                prefetch_w(saptr.add(i + 2 * PREFETCH_DIST));
            }
            for k in 0..4 {
                let s = *saptr.add(i + PREFETCH_DIST + k);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tptr.add(su - 1));
                prefetch_r(tptr.add(su - 2));
            }
            for k in 0..4 {
                let p = *saptr.add(i + k);
                *saptr.add(i + k) = p ^ SAINT_MIN;
                if p > 0 {
                    let pm = (p - 1) as usize;
                    let c1 = *tptr.add(pm);
                    let c0 = *tptr.add(pm - usize::from(pm > 0));
                    let dst = *ind.add(c1 as usize) as usize;
                    *ind.add(c1 as usize) = (dst + 1) as i32;
                    *saptr.add(dst) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
                }
            }
            i += 4;
        }
        while i < n {
            let p = *saptr.add(i);
            *saptr.add(i) = p ^ SAINT_MIN;
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tptr.add(pm);
                let c0 = *tptr.add(pm - usize::from(pm > 0));
                let dst = *ind.add(c1 as usize) as usize;
                *ind.add(c1 as usize) = (dst + 1) as i32;
                *saptr.add(dst) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
            }
            i += 1;
        }

        // 2. Right-to-left S-type induction using `bucket_end` (`buckets[7*256..]`)
        let ind = bptr.add(7 * ALPHABET_SIZE);
        let mut idx = n as isize - 1;
        let fast_lo = (PREFETCH_DIST + 3) as isize;
        while idx >= fast_lo {
            let iu = idx as usize;
            if iu >= 2 * PREFETCH_DIST {
                prefetch_w(saptr.add(iu - 2 * PREFETCH_DIST));
            }
            for k in 0..4 {
                let s = *saptr.add(iu - PREFETCH_DIST - k);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tptr.add(su - 1));
                prefetch_r(tptr.add(su - 2));
            }
            for k in 0..4 {
                let p = *saptr.add(iu - k);
                if p > 0 {
                    let pm = (p - 1) as usize;
                    let c1 = *tptr.add(pm);
                    let c0 = *tptr.add(pm - usize::from(pm > 0));
                    let dst = (*ind.add(c1 as usize) - 1) as usize;
                    *ind.add(c1 as usize) = dst as i32;
                    *saptr.add(dst) = (pm as i32) | ((u32::from(c0 > c1) << 31) as i32);
                } else {
                    *saptr.add(iu - k) = p & SAINT_MAX;
                }
            }
            idx -= 4;
        }
        while idx >= 0 {
            let iu = idx as usize;
            let p = *saptr.add(iu);
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tptr.add(pm);
                let c0 = *tptr.add(pm - usize::from(pm > 0));
                let dst = (*ind.add(c1 as usize) - 1) as usize;
                *ind.add(c1 as usize) = dst as i32;
                *saptr.add(dst) = (pm as i32) | ((u32::from(c0 > c1) << 31) as i32);
            } else {
                *saptr.add(iu) = p & SAINT_MAX;
            }
            idx -= 1;
        }
    }
}

#[inline(never)]
fn induce_final_bwt_8u(t: &[u8], sa: &mut [i32], n: usize, buckets: &mut [i32]) -> i32 {
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let bptr = buckets.as_mut_ptr();

    // SAFETY: `buckets` has length `8 * 256`, `n >= 2`.
    unsafe {
        let ind = bptr.add(6 * ALPHABET_SIZE);
        let c_last = *tptr.add(n - 1) as usize;
        let mark = (u32::from(*tptr.add(n - 2) < *tptr.add(n - 1)) << 31) as i32;
        let dst = *ind.add(c_last) as usize;
        *ind.add(c_last) = (dst + 1) as i32;
        *saptr.add(dst) = ((n - 1) as i32) | mark;

        let mut i = 0usize;
        let fast_end = n.saturating_sub(PREFETCH_DIST + 3);
        while i < fast_end {
            if i + 2 * PREFETCH_DIST < n {
                prefetch_w(saptr.add(i + 2 * PREFETCH_DIST));
            }
            for k in 0..4 {
                let s = *saptr.add(i + PREFETCH_DIST + k);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tptr.add(su - 1));
                prefetch_r(tptr.add(su - 2));
            }
            for k in 0..4 {
                let p = *saptr.add(i + k);
                if p > 0 {
                    let pm = (p - 1) as usize;
                    let c1 = *tptr.add(pm);
                    let c0 = *tptr.add(pm - usize::from(pm > 0));
                    *saptr.add(i + k) = (c1 as i32) | SAINT_MIN;
                    let dst = *ind.add(c1 as usize) as usize;
                    *ind.add(c1 as usize) = (dst + 1) as i32;
                    *saptr.add(dst) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
                } else {
                    *saptr.add(i + k) = p & SAINT_MAX;
                }
            }
            i += 4;
        }
        while i < n {
            let p = *saptr.add(i);
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tptr.add(pm);
                let c0 = *tptr.add(pm - usize::from(pm > 0));
                *saptr.add(i) = (c1 as i32) | SAINT_MIN;
                let dst = *ind.add(c1 as usize) as usize;
                *ind.add(c1 as usize) = (dst + 1) as i32;
                *saptr.add(dst) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
            } else {
                *saptr.add(i) = p & SAINT_MAX;
            }
            i += 1;
        }

        let ind = bptr.add(7 * ALPHABET_SIZE);
        let mut index = -1i32;
        let mut idx = n as isize - 1;
        let fast_lo = (PREFETCH_DIST + 3) as isize;
        while idx >= fast_lo {
            let iu = idx as usize;
            if iu >= 2 * PREFETCH_DIST {
                prefetch_w(saptr.add(iu - 2 * PREFETCH_DIST));
            }
            for k in 0..4 {
                let s = *saptr.add(iu - PREFETCH_DIST - k);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tptr.add(su - 1));
                prefetch_r(tptr.add(su - 2));
            }
            for k in 0..4 {
                let p = *saptr.add(iu - k);
                if p > 0 {
                    let pm = (p - 1) as usize;
                    let c1 = *tptr.add(pm);
                    let c0 = *tptr.add(pm - usize::from(pm > 0));
                    *saptr.add(iu - k) = c1 as i32;
                    let dst = (*ind.add(c1 as usize) - 1) as usize;
                    *ind.add(c1 as usize) = dst as i32;
                    *saptr.add(dst) = if c0 <= c1 {
                        pm as i32
                    } else {
                        (c0 as i32) | SAINT_MIN
                    };
                } else {
                    *saptr.add(iu - k) = p & SAINT_MAX;
                    if p == 0 {
                        index = (iu - k) as i32;
                    }
                }
            }
            idx -= 4;
        }
        while idx >= 0 {
            let iu = idx as usize;
            let p = *saptr.add(iu);
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tptr.add(pm);
                let c0 = *tptr.add(pm - usize::from(pm > 0));
                *saptr.add(iu) = c1 as i32;
                let dst = (*ind.add(c1 as usize) - 1) as usize;
                *ind.add(c1 as usize) = dst as i32;
                *saptr.add(dst) = if c0 <= c1 {
                    pm as i32
                } else {
                    (c0 as i32) | SAINT_MIN
                };
            } else {
                *saptr.add(iu) = p & SAINT_MAX;
                if p == 0 {
                    index = iu as i32;
                }
            }
            idx -= 1;
        }
        index
    }
}

#[inline(never)]
fn induce_final_bwt_aux_8u(
    t: &[u8],
    sa: &mut [i32],
    n: usize,
    buckets: &mut [i32],
    r: usize,
    aux: &mut [i32],
) {
    let rm = r - 1;
    let rshift = r.trailing_zeros();
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let bptr = buckets.as_mut_ptr();
    let aptr = aux.as_mut_ptr();

    // SAFETY: `buckets` has length `8 * 256`, `aux.len() >= (n - 1) / r + 1`.
    unsafe {
        let ind = bptr.add(6 * ALPHABET_SIZE);
        let c_last = *tptr.add(n - 1) as usize;
        let mark = (u32::from(*tptr.add(n - 2) < *tptr.add(n - 1)) << 31) as i32;
        let dst = *ind.add(c_last) as usize;
        *ind.add(c_last) = (dst + 1) as i32;
        *saptr.add(dst) = ((n - 1) as i32) | mark;
        if ((n - 1) & rm) == 0 {
            *aptr.add((n - 1) >> rshift) = (dst + 1) as i32;
        }

        for i in 0..n {
            if i + PREFETCH_DIST < n {
                let s = *saptr.add(i + PREFETCH_DIST);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tptr.add(su - 1));
                prefetch_r(tptr.add(su - 2));
            }
            let p = *saptr.add(i);
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tptr.add(pm);
                let c0 = *tptr.add(pm - usize::from(pm > 0));
                *saptr.add(i) = (c1 as i32) | SAINT_MIN;
                let dst = *ind.add(c1 as usize) as usize;
                *ind.add(c1 as usize) = (dst + 1) as i32;
                *saptr.add(dst) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
                if (pm & rm) == 0 {
                    *aptr.add(pm >> rshift) = (dst + 1) as i32;
                }
            } else {
                *saptr.add(i) = p & SAINT_MAX;
            }
        }

        let ind = bptr.add(7 * ALPHABET_SIZE);
        for iu in (0..n).rev() {
            if iu >= PREFETCH_DIST {
                let s = *saptr.add(iu - PREFETCH_DIST);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tptr.add(su - 1));
                prefetch_r(tptr.add(su - 2));
            }
            let p = *saptr.add(iu);
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tptr.add(pm);
                let c0 = *tptr.add(pm - usize::from(pm > 0));
                *saptr.add(iu) = c1 as i32;
                let dst = (*ind.add(c1 as usize) - 1) as usize;
                *ind.add(c1 as usize) = dst as i32;
                *saptr.add(dst) = if c0 <= c1 {
                    pm as i32
                } else {
                    (c0 as i32) | SAINT_MIN
                };
                if (pm & rm) == 0 {
                    *aptr.add(pm >> rshift) = (dst + 1) as i32;
                }
            } else {
                *saptr.add(iu) = p & SAINT_MAX;
            }
        }
    }
}

/// Packs `sa[..len]` low bytes into `out[..len]` (AVX2 accelerated when available).
pub(crate) fn copy_bwt_bytes(out: &mut [u8], sa: &[i32]) {
    let n = out.len();
    debug_assert_eq!(n, sa.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` runtime feature check passed.
        unsafe { copy_bwt_bytes_avx2(out, sa) };
        return;
    }
    for (d, &s) in out.iter_mut().zip(sa.iter()) {
        *d = s as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn copy_bwt_bytes_avx2(out: &mut [u8], sa: &[i32]) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_packus_epi16, _mm256_packus_epi32,
        _mm256_permute4x64_epi64, _mm256_storeu_si256,
    };
    let n = out.len().min(sa.len());
    let mut i = 0usize;
    let sptr = sa.as_ptr();
    let dptr = out.as_mut_ptr();
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` for both `sa` and `out`.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(sptr.add(i) as *const __m256i),
                _mm256_loadu_si256(sptr.add(i + 8) as *const __m256i),
                _mm256_loadu_si256(sptr.add(i + 16) as *const __m256i),
                _mm256_loadu_si256(sptr.add(i + 24) as *const __m256i),
            )
        };
        // Each lane holds 0..=255 so packus_epi32 -> packus_epi16 preserves exact bytes
        let p01 = _mm256_packus_epi32(v0, v1); // [a0..3, b0..3 | a4..7, b4..7]
        let p23 = _mm256_packus_epi32(v2, v3); // [c0..3, d0..3 | c4..7, d4..7]
        let p01 = _mm256_permute4x64_epi64::<0xD8>(p01); // [a0..7 | b0..7]
        let p23 = _mm256_permute4x64_epi64::<0xD8>(p23); // [c0..7 | d0..7]
        let packed = _mm256_packus_epi16(p01, p23); // [a0..7, c0..7 | b0..7, d0..7]
        let packed = _mm256_permute4x64_epi64::<0xD8>(packed); // [a0..7, b0..7 | c0..7, d0..7]
        // SAFETY: `i + 32 <= n <= out.len()`.
        unsafe { _mm256_storeu_si256(dptr.add(i) as *mut __m256i, packed) };
        i += 32;
    }
    while i < n {
        out[i] = sa[i] as u8;
        i += 1;
    }
}

pub(crate) enum Mode<'a> {
    Sa,
    Bwt,
    BwtAux { r: usize, aux: &'a mut [i32] },
}

fn sais_main_8u(
    ctx: &mut Context,
    t: &[u8],
    sa: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    mode: Mode<'_>,
    sp: &mut Span,
) -> i32 {
    let n = t.len();
    ctx.buckets.resize(8 * ALPHABET_SIZE, 0);
    let buckets = &mut ctx.buckets[..8 * ALPHABET_SIZE];

    let m = count_and_gather_lms_suffixes_8u(t, sa, buckets);
    let _k = initialize_buckets_start_and_end_8u(buckets, freq);
    sp.num("lms", m as u64);
    sp.phase("classify");

    if m > 0 {
        let first_lms_suffix = sa[n - m] as usize;
        let left_suffixes_count =
            initialize_buckets_for_lms_radix_sort_8u(t, buckets, first_lms_suffix);

        radix_sort_lms_suffixes_8u(t, sa, buckets, n - m + 1, m - 1);
        sp.phase("lms_sort");

        initialize_buckets_for_partial_sorting_8u(t, buckets, first_lms_suffix, left_suffixes_count);
        induce_partial_order_8u(t, sa, n, buckets, first_lms_suffix, left_suffixes_count);
        sp.phase("partial");

        // SAFETY: `sa.len() == n`, `sa[0..m]` holds the sorted group-marked LMS suffixes, `m <= n / 2`.
        let names = unsafe { sais32::renumber_and_gather_lms_suffixes(sa.as_mut_ptr(), n as isize, m as isize, 0, None) }
            as usize;
        sp.num("names", names as u64);
        sp.phase("renumber");
        if names < m {
            let saptr = sa.as_mut_ptr();
            // SAFETY: the reduced string `T'` (values `0..names`) lives at `sa[n - m .. n]`, the
            // recursion writes `SA'` into `sa[0..m]` and uses `sa[m .. n - m]` as free space.
            unsafe {
                sais32::main_32s_entry(saptr.add(n - m), saptr, m as isize, names as isize, (n - 2 * m) as isize);
            }
            let m2 = gather_lms_suffixes_8u(t, sa, m);
            debug_assert_eq!(m2, m);
            // SAFETY: `sa[0..m]` holds reduced ranks `< m` into the LMS list `sa[n - m .. n]`.
            unsafe { sais32::reconstruct_lms_suffixes(sa.as_mut_ptr(), n as isize, m as isize) };
        }
        sp.phase("recursion");

        place_lms_suffixes_interval_8u(sa, n, m, buckets);
    } else {
        sa[..n].fill(0);
    }
    sp.phase("place");

    let index = match mode {
        Mode::Sa => {
            induce_final_sa_8u(t, sa, n, buckets);
            0
        }
        Mode::Bwt => induce_final_bwt_8u(t, sa, n, buckets),
        Mode::BwtAux { r, aux } => {
            induce_final_bwt_aux_8u(t, sa, n, buckets, r, aux);
            0
        }
    };
    sp.phase("final");
    index
}

/// Constructs the suffix array of `text` into `sa` using a reusable [`Context`].
///
/// # Errors
/// Returns [`Error::InvalidInput`] or [`Error::BufferTooSmall`] if `text` is too large or `sa.len() < text.len()`.
pub fn libsais_with_ctx(
    ctx: &mut Context,
    text: &[u8],
    sa: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
) -> Result<(), Error> {
    let n = text.len();
    if n > SAINT_MAX as usize {
        return Err(Error::InvalidInput);
    }
    if sa.len() < n {
        return Err(Error::BufferTooSmall);
    }
    let mut sp = Span::start("sa");
    sp.num("n", n as u64);
    if n <= 1 {
        if let Some(f) = freq {
            f.fill(0);
            if n == 1 {
                f[text[0] as usize] = 1;
            }
        }
        if n == 1 {
            sa[0] = 0;
        }
        sp.finish();
        return Ok(());
    }
    crate::advise_huge_pages(ctx, &mut sa[..n]);
    sais_main_8u(ctx, text, &mut sa[..n], freq, Mode::Sa, &mut sp);
    sp.finish();
    Ok(())
}

/// Constructs the suffix array of `text` into `sa`.
///
/// # Errors
/// Returns [`Error`] on invalid input or undersized buffer.
pub fn libsais(
    text: &[u8],
    sa: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
) -> Result<(), Error> {
    let mut ctx = Context::new();
    libsais_with_ctx(&mut ctx, text, sa, freq)
}

/// Constructs the suffix array of integer array `text` with alphabet `0..k`.
///
/// # Errors
/// Returns [`Error`] if any element of `text` is outside `0..k` or `sa.len() < text.len()`.
pub fn libsais_int(text: &[i32], sa: &mut [i32], k: usize) -> Result<(), Error> {
    let n = text.len();
    if n > SAINT_MAX as usize || k > SAINT_MAX as usize {
        return Err(Error::InvalidInput);
    }
    if sa.len() < n {
        return Err(Error::BufferTooSmall);
    }
    if n == 0 {
        return Ok(());
    }
    let mut max = 0i32;
    for &v in text {
        if v < 0 || (v as usize) >= k {
            return Err(Error::InvalidInput);
        }
        max = max.max(v);
    }
    if n == 1 {
        sa[0] = 0;
        return Ok(());
    }
    let mut sp = Span::start("sa_int");
    sp.num("n", n as u64);
    sp.num("k", max as u64 + 1);
    // The recursion temporarily marks symbols in `T`, so it works on a private copy. Using the
    // tight alphabet `max + 1` (instead of a possibly huge caller `k`) bounds bucket memory.
    let mut t = text.to_vec();
    sp.phase("copy");
    // SAFETY: `t[0..n]` and `sa[0..n]` are valid and disjoint, every `t[i]` is in `0..=max`, `n >= 2`.
    unsafe {
        sais32::main_32s_entry(t.as_mut_ptr(), sa.as_mut_ptr(), n as isize, max as isize + 1, 0);
    }
    sp.phase("recursion");
    sp.finish();
    Ok(())
}

/// Constructs the Burrows-Wheeler Transform of `text` into `out`, returning the 1-based primary index.
///
/// # Errors
/// Returns [`Error`] on invalid input or undersized buffers (`out.len() < n` or `work.len() < n`).
pub fn libsais_bwt_with_ctx(
    ctx: &mut Context,
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
) -> Result<i32, Error> {
    let n = text.len();
    if n > SAINT_MAX as usize {
        return Err(Error::InvalidInput);
    }
    if out.len() < n || work.len() < n {
        return Err(Error::BufferTooSmall);
    }
    let mut sp = Span::start("bwt");
    sp.num("n", n as u64);
    if n <= 1 {
        if let Some(f) = freq {
            f.fill(0);
            if n == 1 {
                f[text[0] as usize] = 1;
            }
        }
        if n == 1 {
            out[0] = text[0];
        }
        sp.finish();
        return Ok(n as i32);
    }

    crate::advise_huge_pages(ctx, &mut work[..n]);
    let idx0 = sais_main_8u(ctx, text, &mut work[..n], freq, Mode::Bwt, &mut sp);
    let primary = (idx0 + 1) as usize;
    out[0] = text[n - 1];
    copy_bwt_bytes(&mut out[1..primary], &work[0..primary - 1]);
    copy_bwt_bytes(&mut out[primary..n], &work[primary..n]);
    sp.phase("copy");
    sp.finish();
    Ok(primary as i32)
}

/// Constructs the Burrows-Wheeler Transform of `text` into `out`, returning the 1-based primary index.
///
/// # Errors
/// Returns [`Error`] on invalid input or undersized buffers.
pub fn libsais_bwt(
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
) -> Result<i32, Error> {
    let mut ctx = Context::new();
    libsais_bwt_with_ctx(&mut ctx, text, out, work, freq)
}

/// Constructs the BWT of `text` with auxiliary indices sampled every `r` bytes (power of two `>= 2`).
///
/// # Errors
/// Returns [`Error`] if `r` is not a power of two `>= 2` or buffers are too small.
pub fn libsais_bwt_aux_with_ctx(
    ctx: &mut Context,
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    r: usize,
    aux: &mut [i32],
) -> Result<(), Error> {
    let n = text.len();
    if n > SAINT_MAX as usize {
        return Err(Error::InvalidInput);
    }
    if r < 2 || !r.is_power_of_two() {
        return Err(Error::InvalidAuxRate);
    }
    if out.len() < n || work.len() < n {
        return Err(Error::BufferTooSmall);
    }
    if n == 0 {
        if let Some(f) = freq {
            f.fill(0);
        }
        // Primary index of the empty input, as C `libsais_bwt_aux` stores it (`I[0] = n`).
        if let Some(a) = aux.first_mut() {
            *a = 0;
        }
        return Ok(());
    }
    let num_aux = (n - 1) / r + 1;
    if aux.len() < num_aux {
        return Err(Error::InvalidAuxRate);
    }
    if n == 1 {
        if let Some(f) = freq {
            f.fill(0);
            f[text[0] as usize] = 1;
        }
        out[0] = text[0];
        aux[0] = 1;
        return Ok(());
    }

    let mut sp = Span::start("bwt_aux");
    sp.num("n", n as u64);
    sp.num("r", r as u64);
    crate::advise_huge_pages(ctx, &mut work[..n]);
    sais_main_8u(
        ctx,
        text,
        &mut work[..n],
        freq,
        Mode::BwtAux {
            r,
            aux: &mut aux[..num_aux],
        },
        &mut sp,
    );
    let primary = aux[0] as usize;
    out[0] = text[n - 1];
    copy_bwt_bytes(&mut out[1..primary], &work[0..primary - 1]);
    copy_bwt_bytes(&mut out[primary..n], &work[primary..n]);
    sp.phase("copy");
    sp.finish();
    Ok(())
}

/// Constructs the BWT of `text` with auxiliary indices sampled every `r` bytes.
///
/// # Errors
/// Returns [`Error`] on invalid arguments or buffers.
pub fn libsais_bwt_aux(
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    r: usize,
    aux: &mut [i32],
) -> Result<(), Error> {
    let mut ctx = Context::new();
    libsais_bwt_aux_with_ctx(&mut ctx, text, out, work, freq, r, aux)
}
