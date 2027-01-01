//! Multi-threaded 8-bit SA-IS driver: port of the `LIBSAIS_OPENMP` code paths of `libsais`
//! 2.12.3 (`libsais_omp`, `libsais_bwt_omp`, `libsais_bwt_aux_omp`) on a [`Team`] of scoped
//! threads.
//!
//! The suffix array (and so the BWT and its auxiliary indices) of a text is unique, so every
//! thread count produces exactly the single-threaded output. The parallel passes are:
//!
//! * LMS counting / gathering: each thread classifies one contiguous slice of `T` (the type at
//!   the slice end is resolved by a forward scan over equal symbols), then re-gathers its LMS
//!   positions straight into their final place while the others clear `SA`.
//! * LMS radix sort: a stable parallel counting sort (per-thread bucket offsets).
//! * Induction scans (partial order and final order, both directions): `SA` is cut into blocks
//!   whose slots cannot be written while the block is scanned (no empty slot inside, or, for the
//!   final left-to-right scan, no active bucket head). Every thread reads its share of the block
//!   and records the symbols (the random `T` accesses), then each thread derives its own bucket
//!   cursors from the per-thread histograms and places its suffixes; the distinct-name counter
//!   `d` of the partial scans is rebased the same way.
//! * LMS renaming, marked-suffix gathering, LMS reconstruction, `SA` clearing and the BWT copy are
//!   split into contiguous ranges.
//!
//! The reduced-problem recursion (`sais32`) and the LMS placement run on the calling thread.

use crate::sais::{self, ALPHABET_SIZE, Mode, PREFETCH_DIST, b2, b4, prefetch_r, prefetch_w};
use crate::sysmon::Span;
use crate::team::{self, SPtr, Team, block_range};
use crate::{Context, Error, sais32};

const SAINT_MIN: i32 = i32::MIN;
const SAINT_MAX: i32 = i32::MAX;
const PD: usize = PREFETCH_DIST;

/// Smallest input that is worth a thread team (`libsais` uses the same bound).
pub(crate) const MIN_PARALLEL_N: usize = 65536;
/// Per-thread symbol cache of the induction blocks (`LIBSAIS_PER_THREAD_CACHE_SIZE`).
const PER_THREAD_CACHE_SIZE: usize = 49152;
/// Blocks smaller than this are scanned by the calling thread (`64 * ALPHABET_SIZE`).
const MIN_PARALLEL_BLOCK: usize = 64 * ALPHABET_SIZE;

#[inline]
fn per_thread_cache_size(threads: usize) -> usize {
    if threads == 2 { 2 * PER_THREAD_CACHE_SIZE } else { PER_THREAD_CACHE_SIZE }
}

/// Per-thread scratch shared with the team through raw pointers.
struct State {
    threads: usize,
    cache_size: usize,
    /// `threads * 1024` per-thread buckets.
    buckets: Vec<i32>,
    /// `threads * cache_size` cached induction symbols.
    sym: Vec<u16>,
    /// `threads * cache_size` cached induced suffixes.
    idx: Vec<i32>,
    /// `threads * cache_size` cached suffix positions (auxiliary-index BWT only).
    pos: Vec<i32>,
    /// Number of cached entries per thread.
    count: Vec<usize>,
    /// Number of distinct-name increments per thread (partial scans).
    names: Vec<i32>,
    /// LMS suffixes found in each thread's slice of `T` (`None` when counted on one thread).
    lms: Option<Vec<usize>>,
}

impl State {
    fn new(threads: usize, aux: bool) -> Self {
        let cache_size = per_thread_cache_size(threads);
        Self {
            threads,
            cache_size,
            buckets: vec![0; threads * 4 * ALPHABET_SIZE],
            sym: vec![0; threads * cache_size],
            idx: vec![0; threads * cache_size],
            pos: if aux { vec![0; threads * cache_size] } else { Vec::new() },
            count: vec![0; threads],
            names: vec![0; threads],
            lms: None,
        }
    }

    /// Largest block handed to the team at once (`threads * (cache - 16 * threads)`).
    fn block_max(&self) -> usize {
        self.threads * (self.cache_size - 16 * self.threads)
    }
}

/// Raw views of [`State`] usable from inside team jobs.
#[derive(Clone, Copy)]
struct StatePtrs {
    buckets: SPtr<i32>,
    sym: SPtr<u16>,
    idx: SPtr<i32>,
    pos: SPtr<i32>,
    count: SPtr<usize>,
    names: SPtr<i32>,
    cache_size: usize,
}

impl StatePtrs {
    fn new(st: &mut State) -> Self {
        Self {
            buckets: SPtr(st.buckets.as_mut_ptr()),
            sym: SPtr(st.sym.as_mut_ptr()),
            idx: SPtr(st.idx.as_mut_ptr()),
            pos: SPtr(st.pos.as_mut_ptr()),
            count: SPtr(st.count.as_mut_ptr()),
            names: SPtr(st.names.as_mut_ptr()),
            cache_size: st.cache_size,
        }
    }

    /// Buckets of thread `tid` (`1024` entries).
    #[inline(always)]
    fn bk(self, tid: usize) -> *mut i32 {
        self.buckets.get().wrapping_add(tid * 4 * ALPHABET_SIZE)
    }
    #[inline(always)]
    fn sym(self, tid: usize) -> *mut u16 {
        self.sym.get().wrapping_add(tid * self.cache_size)
    }
    #[inline(always)]
    fn idx(self, tid: usize) -> *mut i32 {
        self.idx.get().wrapping_add(tid * self.cache_size)
    }
    #[inline(always)]
    fn pos(self, tid: usize) -> *mut i32 {
        self.pos.get().wrapping_add(tid * self.cache_size)
    }
}

/// Fills `sa[start .. start + len]` with zeros on the team.
fn par_zero(team: &Team<'_>, sa: SPtr<i32>, start: usize, len: usize) {
    if len < MIN_PARALLEL_N || team.threads() == 1 {
        // SAFETY: the caller owns `sa[start .. start + len]`.
        unsafe { std::ptr::write_bytes(sa.get().add(start), 0, len) };
        return;
    }
    let threads = team.threads();
    team.run(&|tid| {
        let (s, size) = block_range(len, threads, tid);
        // SAFETY: disjoint sub-ranges of the caller-owned `sa[start .. start + len]`.
        unsafe { std::ptr::write_bytes(sa.get().add(start + s), 0, size) };
    });
}

// ============================================================================
// LMS counting and gathering
// ============================================================================

/// Type (`1` = L, `0` = S) of suffix `j`, resolved by scanning forward over equal symbols.
fn suffix_type(t: &[u8], j: usize) -> u64 {
    let n = t.len();
    let mut k = j;
    while k + 1 < n && t[k] == t[k + 1] {
        k += 1;
    }
    if k + 1 == n { 1 } else { u64::from(t[k] > t[k + 1]) }
}

/// Scalar twin of `classify::count_and_gather_lms_suffixes_8u_range_avx2` (same contract).
///
/// # Safety
/// See the AVX2 kernel.
#[allow(clippy::too_many_arguments)]
unsafe fn count_and_gather_range_scalar(
    t: &[u8],
    sa: *mut i32,
    hi: usize,
    f_hi: u64,
    stop: usize,
    zero: bool,
    top: usize,
    buckets: Option<&mut [i32]>,
) -> usize {
    let mut m = top;
    let mut c0 = t[hi] as usize;
    let mut f0 = f_hi;
    let mut counts = buckets;
    if let Some(b) = &mut counts {
        b[..4 * ALPHABET_SIZE].fill(0);
    }
    let mut i = hi;
    while i > stop {
        i -= 1;
        let c1 = c0;
        c0 = t[i] as usize;
        let f1 = f0;
        f0 = u64::from(c0 + (f1 as usize) > c1);
        if f0 & !f1 != 0 {
            // SAFETY: an LMS position; the caller guarantees room for all of them in the region.
            unsafe { *sa.add(m) = (i + 1) as i32 };
            m = m.wrapping_sub(1);
        }
        if let Some(b) = &mut counts {
            b[b4(c1, (f1 + f1 + f0) as usize)] += 1;
        }
    }
    if zero && let Some(b) = &mut counts {
        b[b4(c0, (f0 + f0) as usize)] += 1;
    }
    top.wrapping_sub(m)
}

/// Counts and gathers the LMS positions of `t[lo .. hi]` (see the AVX2 kernel for the contract).
///
/// # Safety
/// See `classify::count_and_gather_lms_suffixes_8u_range_avx2`.
#[allow(clippy::too_many_arguments)]
unsafe fn count_and_gather_range(
    t: &[u8],
    sa: *mut i32,
    hi: usize,
    f_hi: u64,
    stop: usize,
    zero: bool,
    top: usize,
    floor: usize,
    buckets: &mut [i32],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if sais::has_avx2_classify() {
        // SAFETY: AVX2, POPCNT and BMI1 were detected; the range contract is forwarded.
        return unsafe {
            crate::classify::count_and_gather_lms_suffixes_8u_range_avx2(t, sa, hi, f_hi, stop, zero, top, floor, buckets)
        };
    }
    let _ = floor;
    // SAFETY: forwarded contract.
    unsafe { count_and_gather_range_scalar(t, sa, hi, f_hi, stop, zero, top, Some(buckets)) }
}

/// Gathers the LMS positions of a slice of `t` (see [`count_and_gather_range`]).
///
/// # Safety
/// See `classify::gather_lms_suffixes_8u_range_avx2`.
unsafe fn gather_range(t: &[u8], sa: *mut i32, hi: usize, f_hi: u64, stop: usize, top: usize, floor: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if sais::has_avx2_classify() {
        // SAFETY: AVX2, POPCNT and BMI1 were detected; the range contract is forwarded.
        return unsafe { crate::classify::gather_lms_suffixes_8u_range_avx2(t, sa, hi, f_hi, stop, top, floor) };
    }
    let _ = floor;
    // SAFETY: forwarded contract.
    unsafe { count_and_gather_range_scalar(t, sa, hi, f_hi, stop, false, top, None) }
}

/// Slice of `T` classified by thread `tid`: `(hi, f_hi, stop, zero)` (see the AVX2 kernel).
fn lms_slice(t: &[u8], threads: usize, tid: usize) -> (usize, u64, usize, bool) {
    let n = t.len();
    let (s, size) = block_range(n, threads, tid);
    let hi = s + size - 1;
    let f_hi = if tid + 1 == threads { 1 } else { suffix_type(t, hi) };
    if tid == 0 { (hi, f_hi, 0, true) } else { (hi, f_hi, s - 1, false) }
}

/// Parallel `count_and_gather_lms_suffixes_8u`: fills `buckets[0..1024]`, gathers the LMS
/// suffixes into `sa[n - m .. n]`, clears `sa[0 .. n - m]` and records the per-thread LMS counts
/// (with their per-symbol histograms in the thread buckets) for the radix sort and the
/// re-gathering after the recursion. Returns `m`.
fn count_and_gather_par(team: &Team<'_>, t: &[u8], sa: &mut [i32], buckets: &mut [i32], st: &mut State) -> usize {
    let n = t.len();
    let threads = team.threads();
    let sap = SPtr(sa.as_mut_ptr());
    let ptrs = StatePtrs::new(st);
    let mut lms = vec![0usize; threads];
    let lmsp = SPtr(lms.as_mut_ptr());

    team.run(&|tid| {
        let (s, _) = block_range(n, threads, tid);
        let (hi, f_hi, stop, zero) = lms_slice(t, threads, tid);
        // SAFETY: thread `tid` owns its 1024 buckets.
        let bk = unsafe { std::slice::from_raw_parts_mut(ptrs.bk(tid), 4 * ALPHABET_SIZE) };
        // SAFETY: thread `tid` owns `sa[s ..= hi]`, which holds at most `(hi - s + 2) / 2` LMS
        // positions (no two are adjacent); `lms[tid]` is written by this thread only.
        unsafe { *lmsp.get().add(tid) = count_and_gather_range(t, sap.get(), hi, f_hi, stop, zero, hi, s, bk) };
    });

    let m: usize = lms.iter().sum();
    buckets[..4 * ALPHABET_SIZE].fill(0);
    for tid in 0..threads {
        let bk = &st.buckets[tid * 4 * ALPHABET_SIZE..(tid + 1) * 4 * ALPHABET_SIZE];
        for (dst, &src) in buckets[..4 * ALPHABET_SIZE].iter_mut().zip(bk) {
            *dst += src;
        }
    }

    // The last slice already sits at `sa[n - lms[last] .. n]`; the others are re-gathered into
    // their final ranges while the team clears `sa[0 .. n - m]`.
    let lms_ref = &lms;
    team.run(&|tid| {
        let above: usize = lms_ref[tid + 1..].iter().sum();
        if tid + 1 < threads && lms_ref[tid] > 0 {
            let (hi, f_hi, stop, _) = lms_slice(t, threads, tid);
            let top = n - 1 - above;
            let floor = top + 1 - lms_ref[tid];
            // SAFETY: `sa[floor ..= top]` is this thread's final LMS range: disjoint from the other
            // threads' ranges, from the last slice (`sa[n - lms[last] ..]`) and from the cleared
            // `sa[0 .. n - m]`; it holds exactly the `lms[tid]` positions found again here.
            let found = unsafe { gather_range(t, sap.get(), hi, f_hi, stop, top, floor) };
            debug_assert_eq!(found, lms_ref[tid]);
        }
        let (cs, csize) = block_range(n - m, threads, tid);
        // SAFETY: disjoint sub-ranges of `sa[0 .. n - m]`, which no other job touches.
        unsafe { std::ptr::write_bytes(sap.get().add(cs), 0, csize) };
    });

    st.lms = Some(lms);
    m
}

/// Parallel stable radix sort of the LMS suffixes `sa[n - m + 1 .. n]` into `sa[0 .. left]`
/// (`buckets[4 * 256 ..]` holds the sequential induction cursors). Requires the per-thread
/// counts of [`count_and_gather_par`].
fn radix_sort_par(team: &Team<'_>, t: &[u8], sa: &mut [i32], m: usize, buckets: &[i32], st: &mut State) {
    let n = t.len();
    let threads = team.threads();
    let sap = SPtr(sa.as_mut_ptr());
    let ptrs = StatePtrs::new(st);
    let lms = st.lms.as_deref().expect("per-thread LMS counts");
    team.run(&|tid| {
        let mut ind = [0i32; ALPHABET_SIZE];
        for (c, slot) in ind.iter_mut().enumerate() {
            let mut v = buckets[4 * ALPHABET_SIZE + b2(c, 0)];
            for later in tid + 1..threads {
                // SAFETY: the thread buckets were finalized by the counting job.
                v -= unsafe { *ptrs.bk(later).add(b4(c, 1)) };
            }
            *slot = v;
        }
        let above: usize = lms[tid..].iter().sum();
        let mut start = n - above;
        let mut size = lms[tid];
        if start == n - m && size > 0 {
            // The first LMS suffix is placed separately (as in the sequential sort).
            start += 1;
            size -= 1;
        }
        let tp = t.as_ptr();
        let s = sap.get();
        let mut i = start + size;
        // SAFETY: thread `tid` reads its own LMS range `sa[start .. start + size]` (inside
        // `sa[n - m .. n]`) and writes the slots `ind[c] - 1, ind[c] - 2, ...` reserved for its
        // suffixes inside `sa[0 .. left]`, which is disjoint from `sa[n - m .. n]`.
        unsafe {
            while i >= start + PD + 4 {
                prefetch_r(s.add(i - 2 * PD));
                for k in 1..=4 {
                    prefetch_r(tp.add(*s.add(i - PD - k) as usize));
                }
                for k in 1..=4 {
                    let p = *s.add(i - k);
                    let c = *tp.add(p as usize) as usize;
                    ind[c] -= 1;
                    *s.add(ind[c] as usize) = p;
                }
                i -= 4;
            }
            while i > start {
                i -= 1;
                let p = *s.add(i);
                let c = *tp.add(p as usize) as usize;
                ind[c] -= 1;
                *s.add(ind[c] as usize) = p;
            }
        }
    });
}

// ============================================================================
// Partial order induction
// ============================================================================

/// Sequential left-to-right partial scan of `sa[start .. end]` (`libsais_partial_sorting_scan_left_to_right_8u`).
///
/// # Safety
/// The scanned entries are valid LMS-derived suffixes `>= 2` (marks in bit 31); `buckets` has
/// `8 * 256` entries; induced targets are inside `sa`.
unsafe fn partial_l2r_range(t: *const u8, sa: *mut i32, buckets: *mut i32, mut d: i32, start: usize, end: usize) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let ind = buckets.add(4 * ALPHABET_SIZE);
        let dist = buckets.add(2 * ALPHABET_SIZE);
        let mut i = start;
        while i < end {
            if i + PD < end {
                prefetch_r(sa.wrapping_add(i + 2 * PD));
                let s = (*sa.add(i + PD) & SAINT_MAX) as usize;
                prefetch_r(t.wrapping_add(s).wrapping_sub(2));
            }
            let raw = *sa.add(i);
            d += i32::from(raw < 0);
            let p = (raw & SAINT_MAX) as usize;
            let c1 = *t.add(p - 1);
            let c2 = *t.add(p - 2);
            let v = b2(c1 as usize, usize::from(c2 >= c1));
            let mark = (u32::from(*dist.add(v) != d) << 31) as i32;
            *dist.add(v) = d;
            let dst = *ind.add(v) as usize;
            *ind.add(v) = (dst + 1) as i32;
            *sa.add(dst) = ((p - 1) as i32) | mark;
            i += 1;
        }
        d
    }
}

/// Sequential right-to-left partial scan of `sa[start .. end]` (descending).
///
/// # Safety
/// As [`partial_l2r_range`].
unsafe fn partial_r2l_range(t: *const u8, sa: *mut i32, buckets: *mut i32, mut d: i32, start: usize, end: usize) -> i32 {
    // SAFETY: see function contract.
    unsafe {
        let ind = buckets;
        let dist = buckets.add(2 * ALPHABET_SIZE);
        let mut i = end;
        while i > start {
            i -= 1;
            if i >= start + PD {
                prefetch_r(sa.wrapping_add(i).wrapping_sub(2 * PD));
                let s = (*sa.add(i - PD) & SAINT_MAX) as usize;
                prefetch_r(t.wrapping_add(s).wrapping_sub(2));
            }
            let raw = *sa.add(i);
            d += i32::from(raw < 0);
            let p = (raw & SAINT_MAX) as usize;
            let c1 = *t.add(p - 1);
            let c2 = *t.add(p - 2);
            let v = b2(c1 as usize, usize::from(c2 > c1));
            let mark = (u32::from(*dist.add(v) != d) << 31) as i32;
            *dist.add(v) = d;
            let dst = (*ind.add(v) - 1) as usize;
            *ind.add(v) = dst as i32;
            *sa.add(dst) = ((p - 1) as i32) | mark;
        }
        d
    }
}

/// Parallel partial scan of the block `sa[bs .. bs + size]`, which contains no empty slot.
/// `L2R` selects the direction. Returns the new distinct-name counter.
#[allow(clippy::too_many_arguments)]
fn partial_block_par<const L2R: bool>(
    team: &Team<'_>,
    t: &[u8],
    sa: SPtr<i32>,
    buckets: &mut [i32],
    mut d: i32,
    bs: usize,
    size: usize,
    ptrs: StatePtrs,
) -> i32 {
    let threads = team.threads();
    // Prepare: symbols and per-thread histograms / last distinct names.
    team.run(&|tid| {
        let (s, sz) = block_range(size, threads, tid);
        let s = bs + s;
        let tp = t.as_ptr();
        // SAFETY: thread `tid` owns its buckets and cache; it only reads its share of the block
        // (no thread writes `sa` during this job) and `T`; entries are suffixes `>= 2`.
        unsafe {
            let ind = ptrs.bk(tid);
            let dist = ind.add(2 * ALPHABET_SIZE);
            std::ptr::write_bytes(ind, 0, 4 * ALPHABET_SIZE);
            let sym = ptrs.sym(tid);
            let sap = sa.get();
            let mut ld = 1i32;
            for k in 0..sz {
                let i = if L2R { s + k } else { s + sz - 1 - k };
                if k + PD < sz {
                    let ip = if L2R { i + PD } else { i - PD };
                    let q = (*sap.add(ip) & SAINT_MAX) as usize;
                    prefetch_r(tp.wrapping_add(q).wrapping_sub(2));
                }
                let raw = *sap.add(i);
                ld += i32::from(raw < 0);
                let p = (raw & SAINT_MAX) as usize;
                let c1 = *tp.add(p - 1);
                let c2 = *tp.add(p - 2);
                let v = if L2R { b2(c1 as usize, usize::from(c2 >= c1)) } else { b2(c1 as usize, usize::from(c2 > c1)) };
                *sym.add(k) = v as u16;
                *ind.add(v) += 1;
                *dist.add(v) = ld;
            }
            *ptrs.names.get().add(tid) = ld - 1;
            *ptrs.count.get().add(tid) = sz;
        }
    });

    let (gi, gd) = if L2R { (4 * ALPHABET_SIZE, 2 * ALPHABET_SIZE) } else { (0, 2 * ALPHABET_SIZE) };
    {
        let gbuckets: &[i32] = buckets;
        team.run(&|tid| {
            let (s, sz) = block_range(size, threads, tid);
            let s = bs + s;
            let mut ind = [0i32; 2 * ALPHABET_SIZE];
            let mut dist = [0i32; 2 * ALPHABET_SIZE];
            ind.copy_from_slice(&gbuckets[gi..gi + 2 * ALPHABET_SIZE]);
            dist.copy_from_slice(&gbuckets[gd..gd + 2 * ALPHABET_SIZE]);
            let mut bd = d;
            let before = if L2R { 0..tid } else { tid + 1..threads };
            for j in before.clone() {
                // Earlier threads in scan order: ascending (L2R) or descending (R2L).
                let other = if L2R { j } else { before.end - 1 - (j - before.start) };
                // SAFETY: the other threads' buckets and counters were finalized by the prepare job.
                unsafe {
                    let oind = ptrs.bk(other);
                    let odist = oind.add(2 * ALPHABET_SIZE);
                    for c in 0..2 * ALPHABET_SIZE {
                        if L2R {
                            ind[c] += *oind.add(c);
                        } else {
                            ind[c] -= *oind.add(c);
                        }
                        let b = *odist.add(c);
                        if b > 0 {
                            dist[c] = b + bd - 1;
                        }
                    }
                    bd += *ptrs.names.get().add(other);
                }
            }
            // SAFETY: thread `tid` re-reads its share of the block and writes each induced suffix
            // to a slot reserved for it by the prefix sums above: these slots are empty slots
            // outside the block (the block has none) and distinct across threads.
            unsafe {
                let sym = ptrs.sym(tid);
                let sap = sa.get();
                for k in 0..sz {
                    let i = if L2R { s + k } else { s + sz - 1 - k };
                    let raw = *sap.add(i);
                    bd += i32::from(raw < 0);
                    let v = *sym.add(k) as usize;
                    let mark = (u32::from(dist[v] != bd) << 31) as i32;
                    dist[v] = bd;
                    let dst = if L2R {
                        let x = ind[v];
                        ind[v] += 1;
                        x
                    } else {
                        ind[v] -= 1;
                        ind[v]
                    };
                    *sap.add(dst as usize) = ((raw & SAINT_MAX) - 1) | mark;
                }
            }
        });
    }

    for j in 0..threads {
        let other = if L2R { j } else { threads - 1 - j };
        // SAFETY: finalized by the prepare job; read on the calling thread only.
        unsafe {
            let oind = ptrs.bk(other);
            let odist = oind.add(2 * ALPHABET_SIZE);
            for c in 0..2 * ALPHABET_SIZE {
                if L2R {
                    buckets[gi + c] += *oind.add(c);
                } else {
                    buckets[gi + c] -= *oind.add(c);
                }
                let b = *odist.add(c);
                if b > 0 {
                    buckets[gd + c] = b + d - 1;
                }
            }
            d += *ptrs.names.get().add(other);
        }
    }
    d
}

/// Parallel `induce_partial_order_8u` (same `buckets` contract as the sequential version).
fn induce_partial_order_par(
    team: &Team<'_>,
    t: &[u8],
    sa: &mut [i32],
    buckets: &mut [i32],
    first_lms_suffix: usize,
    left_suffixes_count: usize,
    st: &mut State,
) {
    let n = t.len();
    let threads = team.threads();
    buckets[2 * ALPHABET_SIZE..4 * ALPHABET_SIZE].fill(0);
    let tp = t.as_ptr();
    let sap = SPtr(sa.as_mut_ptr());
    let ptrs = StatePtrs::new(st);
    let block_max = st.block_max();

    // Seed suffix `n - 1`.
    let mut d = 1i32;
    {
        let v = b2(t[n - 1] as usize, usize::from(t[n - 2] >= t[n - 1]));
        let dst = buckets[4 * ALPHABET_SIZE + v] as usize;
        buckets[4 * ALPHABET_SIZE + v] += 1;
        sa[dst] = ((n - 1) as i32) | SAINT_MIN;
        buckets[2 * ALPHABET_SIZE + v] = d;
    }

    // 1. Left-to-right scan over `0 .. left_suffixes_count`.
    let mut bstart = 0usize;
    while bstart < left_suffixes_count {
        if sa[bstart] == 0 {
            bstart += 1;
            continue;
        }
        let max_end = (bstart + block_max).min(left_suffixes_count);
        let mut bend = bstart + 1;
        while bend < max_end && sa[bend] != 0 {
            bend += 1;
        }
        if bend - bstart < MIN_PARALLEL_BLOCK {
            // SAFETY: sequential scan of a valid block (see `partial_l2r_range`).
            d = unsafe { partial_l2r_range(tp, sap.get(), buckets.as_mut_ptr(), d, bstart, bend) };
        } else {
            d = partial_block_par::<true>(team, t, sap, buckets, d, bstart, bend - bstart, ptrs);
        }
        bstart = bend;
    }

    // 2. Shift group markers inside each S-bucket (independent buckets).
    {
        let gb: &[i32] = buckets;
        team.run(&|tid| {
            for c_idx in (1..ALPHABET_SIZE).rev().skip(tid).step_by(threads) {
                let c = b2(c_idx, 0);
                let hi = gb[4 * ALPHABET_SIZE + c] as isize - 1;
                let lo = gb[c - b2(1, 0)] as isize;
                assert!(lo >= 0 && hi < n as isize);
                let mut s = SAINT_MIN;
                let mut idx = hi;
                // SAFETY: bucket ranges `lo ..= hi` of distinct symbols are disjoint, and every
                // symbol is handled by exactly one thread.
                unsafe {
                    let p0 = sap.get();
                    while idx >= lo {
                        if idx >= PD as isize {
                            prefetch_w(p0.wrapping_offset(idx - PD as isize));
                        }
                        let q = p0.offset(idx);
                        let p = *q;
                        *q = p ^ ((p ^ s) & SAINT_MIN);
                        s = p;
                        idx -= 1;
                    }
                }
            }
        });
    }

    // 3. Right-to-left scan over `left_suffixes_count + 1 .. n - first_lms_suffix`.
    let scan_start = left_suffixes_count + 1;
    let scan_end = n - first_lms_suffix;
    if scan_end <= scan_start {
        return;
    }
    let mut bstart = scan_end as isize - 1;
    while bstart >= scan_start as isize {
        let i = bstart as usize;
        if sa[i] == 0 {
            bstart -= 1;
            continue;
        }
        let max_end = (bstart - block_max as isize).max(scan_start as isize - 1);
        let mut bend = bstart - 1;
        while bend > max_end && sa[bend as usize] != 0 {
            bend -= 1;
        }
        let lo = (bend + 1) as usize;
        let size = i + 1 - lo;
        if size < MIN_PARALLEL_BLOCK {
            // SAFETY: sequential scan of a valid block (see `partial_r2l_range`).
            d = unsafe { partial_r2l_range(tp, sap.get(), buckets.as_mut_ptr(), d, lo, i + 1) };
        } else {
            d = partial_block_par::<false>(team, t, sap, buckets, d, lo, size, ptrs);
        }
        bstart = bend;
    }
}

// ============================================================================
// LMS renaming, gathering and reconstruction
// ============================================================================

/// Parallel `renumber_and_gather_lms_suffixes` (8-bit level, `fs = 0`).
fn renumber_and_gather_par(team: &Team<'_>, sa: &mut [i32], n: usize, m: usize, st: &mut State) -> usize {
    let threads = team.threads();
    let sap = SPtr(sa.as_mut_ptr());
    par_zero(team, sap, m, n >> 1);

    let mut negatives = vec![0usize; threads];
    let negp = SPtr(negatives.as_mut_ptr());
    team.run(&|tid| {
        let (s, sz) = block_range(m, threads, tid);
        // SAFETY: reads of the sorted LMS range `sa[0 .. m]` only.
        let block = unsafe { std::slice::from_raw_parts(sap.get().add(s), sz) };
        let count = block.iter().filter(|&&p| p < 0).count();
        // SAFETY: slot `tid` is written by this thread only.
        unsafe { *negp.get().add(tid) = count };
    });
    let negs = &negatives;
    team.run(&|tid| {
        let (s, sz) = block_range(m, threads, tid);
        let mut name = negs[..tid].iter().sum::<usize>() as i32;
        // SAFETY: `sa[m + (p >> 1)]` is unique per LMS position `p` (LMS positions are at least
        // two apart) and lies in `sa[m .. m + n / 2]`, disjoint from the read range `sa[0 .. m]`.
        unsafe {
            let s0 = sap.get();
            let sam = s0.add(m);
            for i in s..s + sz {
                if i + PD < s + sz {
                    prefetch_w(sam.wrapping_add(((*s0.add(i + PD) & SAINT_MAX) >> 1) as usize));
                }
                let p = *s0.add(i);
                *sam.add(((p & SAINT_MAX) >> 1) as usize) = name | SAINT_MIN;
                name += i32::from(p < 0);
            }
        }
    });
    let name = negatives.iter().sum::<usize>() as isize;

    // SAFETY: `sa[0..n]` valid; sorted LMS suffixes in `sa[0..m]`, names in `sa[m .. m + n/2]`;
    // the resolver passes split their work over `team` like the C `_omp` passes.
    let name = unsafe {
        sais32::resolve_nonunique_lms_suffixes(
            sap.get(),
            n as isize,
            m as isize,
            name,
            true,
            Some(sais32::ResolveTeam { team, scale: 1 }),
        )
    } as usize;
    if name < m {
        gather_marked_par(team, sap, n, m, st);
    } else {
        team.run(&|tid| {
            let (s, sz) = block_range(m, threads, tid);
            // SAFETY: disjoint sub-ranges of `sa[0 .. m]`.
            let block = unsafe { std::slice::from_raw_parts_mut(sap.get().add(s), sz) };
            for v in block {
                *v &= SAINT_MAX;
            }
        });
    }
    name
}

/// Parallel `gather_marked_lms_suffixes` (`sa[m .. m + n / 2]` -> `sa[n - names .. n]`).
fn gather_marked_par(team: &Team<'_>, sa: SPtr<i32>, n: usize, m: usize, st: &mut State) {
    let threads = team.threads();
    let half = n >> 1;
    let mut position = vec![0usize; threads];
    let posp = SPtr(position.as_mut_ptr());
    let countp = SPtr(st.count.as_mut_ptr());
    team.run(&|tid| {
        let (s, sz) = block_range(half, threads, tid);
        let mut l = if tid + 1 < threads { m + s + sz } else { n };
        let end = l;
        // SAFETY: the compaction cursor `l - 1` never drops below the read cursor `i`, so each
        // thread writes inside its own block `sa[m + s .. m + s + sz]`, except the last one,
        // which writes below `n` and above its block start (it reads at most `sz` entries).
        unsafe {
            let p = sa.get();
            let mut i = m + s + sz;
            while i > m + s {
                i -= 1;
                if i >= m + s + PD {
                    prefetch_r(p.add(i - PD));
                }
                let v = *p.add(i);
                *p.add(l - 1) = v & SAINT_MAX;
                l -= usize::from(v < 0);
            }
            *posp.get().add(tid) = l;
            *countp.get().add(tid) = end - l;
        }
    });
    let mut dst = n;
    for tid in (0..threads).rev() {
        let count = st.count[tid];
        dst -= count;
        if tid + 1 != threads && count > 0 {
            // SAFETY: ranges inside `sa[m .. n]`; `ptr::copy` handles overlap.
            unsafe { std::ptr::copy(sa.get().add(position[tid]), sa.get().add(dst), count) };
        }
    }
}

/// Parallel `gather_lms_suffixes_8u` after the recursion (re-gathers every slice of `T` into its
/// final range inside `sa[n - m .. n]`, never touching `sa[0 .. m]`).
fn gather_lms_par(team: &Team<'_>, t: &[u8], sa: &mut [i32], m: usize, st: &State) {
    let n = t.len();
    let threads = team.threads();
    match st.lms.as_deref() {
        Some(lms) if lms.len() == threads => {
            let sap = SPtr(sa.as_mut_ptr());
            team.run(&|tid| {
                if lms[tid] == 0 {
                    return;
                }
                let above: usize = lms[tid + 1..].iter().sum();
                let (hi, f_hi, stop, _) = lms_slice(t, threads, tid);
                let top = n - 1 - above;
                let floor = top + 1 - lms[tid];
                // SAFETY: `sa[floor ..= top]` is this thread's final LMS range (disjoint from the
                // other threads' ranges and inside `sa[n - m .. n]`, above the recursion output).
                let found = unsafe { gather_range(t, sap.get(), hi, f_hi, stop, top, floor) };
                debug_assert_eq!(found, lms[tid]);
            });
        }
        _ => {
            let m2 = sais::gather_lms_suffixes_8u(t, sa, m);
            debug_assert_eq!(m2, m);
        }
    }
}

/// Parallel `reconstruct_lms_suffixes`: `sa[i] = sa[n - m + sa[i]]` for `i < m`.
fn reconstruct_par(team: &Team<'_>, sa: &mut [i32], n: usize, m: usize) {
    let threads = team.threads();
    let sap = SPtr(sa.as_mut_ptr());
    team.run(&|tid| {
        let (s, sz) = block_range(m, threads, tid);
        // SAFETY: each thread rewrites its own sub-range of `sa[0 .. m]` from `sa[n - m .. n]`
        // (ranks `< m`), which nobody writes (`m <= n / 2`).
        unsafe {
            let p = sap.get();
            let src = p.add(n - m);
            for i in s..s + sz {
                if i + PD < s + sz {
                    prefetch_r(src.wrapping_add(*p.add(i + PD) as usize));
                }
                *p.add(i) = *src.add(*p.add(i) as usize);
            }
        }
    });
}

// ============================================================================
// Final order induction
// ============================================================================

const MODE_SA: u8 = 0;
const MODE_BWT: u8 = 1;
const MODE_AUX: u8 = 2;

/// Auxiliary-index sink of the BWT-aux mode.
#[derive(Clone, Copy)]
struct Aux {
    ptr: SPtr<i32>,
    rm: usize,
    rshift: u32,
}

/// Sequential final left-to-right scan of `sa[start .. end]` (`MODE` = SA / BWT / BWT-aux).
///
/// # Safety
/// `sa[0..n]` valid with `n = t.len() >= 2`; `ind` = 256 cursors; induced targets inside `sa`.
unsafe fn final_l2r_range<const MODE: u8>(t: &[u8], sa: *mut i32, ind: *mut i32, aux: Aux, start: usize, end: usize) {
    let tp = t.as_ptr();
    // SAFETY: see function contract.
    unsafe {
        for i in start..end {
            if i + PD < end {
                let s = *sa.add(i + PD);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tp.add(su - 1));
            }
            let p = *sa.add(i);
            if MODE == MODE_SA {
                *sa.add(i) = p ^ SAINT_MIN;
            }
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tp.add(pm);
                let c0 = *tp.add(pm - usize::from(pm > 0));
                if MODE != MODE_SA {
                    *sa.add(i) = (c1 as i32) | SAINT_MIN;
                }
                let dst = *ind.add(c1 as usize) as usize;
                *ind.add(c1 as usize) = (dst + 1) as i32;
                *sa.add(dst) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
                if MODE == MODE_AUX && (pm & aux.rm) == 0 {
                    *aux.ptr.get().add(pm >> aux.rshift) = (dst + 1) as i32;
                }
            } else if MODE != MODE_SA {
                *sa.add(i) = p & SAINT_MAX;
            }
        }
    }
}

/// Sequential final right-to-left scan of `sa[start .. end]`; returns the BWT primary slot if
/// suffix `0` was met (`-1` otherwise).
///
/// # Safety
/// As [`final_l2r_range`].
unsafe fn final_r2l_range<const MODE: u8>(t: &[u8], sa: *mut i32, ind: *mut i32, aux: Aux, start: usize, end: usize) -> i32 {
    let tp = t.as_ptr();
    let mut index = -1i32;
    // SAFETY: see function contract.
    unsafe {
        let mut i = end;
        while i > start {
            i -= 1;
            if i >= start + PD {
                let s = *sa.add(i - PD);
                let su = if s >= 2 { s as usize } else { 2 };
                prefetch_r(tp.add(su - 1));
            }
            let p = *sa.add(i);
            if p > 0 {
                let pm = (p - 1) as usize;
                let c1 = *tp.add(pm);
                let c0 = *tp.add(pm - usize::from(pm > 0));
                let dst = (*ind.add(c1 as usize) - 1) as usize;
                *ind.add(c1 as usize) = dst as i32;
                if MODE == MODE_SA {
                    *sa.add(dst) = (pm as i32) | ((u32::from(c0 > c1) << 31) as i32);
                } else {
                    *sa.add(i) = c1 as i32;
                    *sa.add(dst) = if c0 <= c1 { pm as i32 } else { (c0 as i32) | SAINT_MIN };
                    if MODE == MODE_AUX && (pm & aux.rm) == 0 {
                        *aux.ptr.get().add(pm >> aux.rshift) = (dst + 1) as i32;
                    }
                }
            } else {
                *sa.add(i) = p & SAINT_MAX;
                if p == 0 {
                    index = i as i32;
                }
            }
        }
    }
    index
}

/// Parallel final scan of the block `sa[bs .. bs + size]` (no slot of it is written while it is
/// scanned). `L2R` selects the direction; `ind` holds the 256 global cursors.
#[allow(clippy::too_many_arguments)]
fn final_block_par<const MODE: u8, const L2R: bool>(
    team: &Team<'_>,
    t: &[u8],
    sa: SPtr<i32>,
    ind: &mut [i32],
    aux: Aux,
    bs: usize,
    size: usize,
    ptrs: StatePtrs,
) {
    let threads = team.threads();
    team.run(&|tid| {
        let (s, sz) = block_range(size, threads, tid);
        let s = bs + s;
        let tp = t.as_ptr();
        // SAFETY: thread `tid` owns its buckets and caches and rewrites only its own share of
        // the block; `T` is read-only.
        unsafe {
            let cnt = ptrs.bk(tid);
            std::ptr::write_bytes(cnt, 0, ALPHABET_SIZE);
            let sym = ptrs.sym(tid);
            let idx = ptrs.idx(tid);
            let pos = ptrs.pos(tid);
            let sap = sa.get();
            let mut count = 0usize;
            for k in 0..sz {
                let i = if L2R { s + k } else { s + sz - 1 - k };
                if k + PD < sz {
                    let q = *sap.add(if L2R { i + PD } else { i - PD });
                    let qu = if q >= 2 { q as usize } else { 2 };
                    prefetch_r(tp.add(qu - 1));
                }
                let p = *sap.add(i);
                if L2R && MODE == MODE_SA {
                    *sap.add(i) = p ^ SAINT_MIN;
                }
                if p > 0 {
                    let pm = (p - 1) as usize;
                    let c1 = *tp.add(pm);
                    let c0 = *tp.add(pm - usize::from(pm > 0));
                    *sym.add(count) = u16::from(c1);
                    *cnt.add(c1 as usize) += 1;
                    if L2R {
                        if MODE != MODE_SA {
                            *sap.add(i) = (c1 as i32) | SAINT_MIN;
                        }
                        *idx.add(count) = (pm as i32) | ((u32::from(c0 < c1) << 31) as i32);
                    } else if MODE == MODE_SA {
                        *idx.add(count) = (pm as i32) | ((u32::from(c0 > c1) << 31) as i32);
                    } else {
                        *sap.add(i) = c1 as i32;
                        *idx.add(count) = if c0 <= c1 { pm as i32 } else { (c0 as i32) | SAINT_MIN };
                        if MODE == MODE_AUX {
                            *pos.add(count) = pm as i32;
                        }
                    }
                    count += 1;
                } else if !L2R || MODE != MODE_SA {
                    *sap.add(i) = p & SAINT_MAX;
                }
            }
            *ptrs.count.get().add(tid) = count;
        }
    });

    {
        let gind: &[i32] = ind;
        team.run(&|tid| {
            let mut bucket = [0i32; ALPHABET_SIZE];
            bucket.copy_from_slice(&gind[..ALPHABET_SIZE]);
            // SAFETY: the other threads' histograms were finalized by the prepare job; the slots
            // written below are distinct across threads (prefix sums of the histograms) and lie
            // outside the block; aux slots are distinct per suffix.
            unsafe {
                if L2R {
                    for other in 0..tid {
                        let oc = ptrs.bk(other);
                        for (c, b) in bucket.iter_mut().enumerate() {
                            *b += *oc.add(c);
                        }
                    }
                } else {
                    for other in tid + 1..threads {
                        let oc = ptrs.bk(other);
                        for (c, b) in bucket.iter_mut().enumerate() {
                            *b -= *oc.add(c);
                        }
                    }
                }
                let sym = ptrs.sym(tid);
                let idx = ptrs.idx(tid);
                let pos = ptrs.pos(tid);
                let sap = sa.get();
                let count = *ptrs.count.get().add(tid);
                for k in 0..count {
                    let c = *sym.add(k) as usize;
                    let dst = if L2R {
                        let x = bucket[c];
                        bucket[c] += 1;
                        x
                    } else {
                        bucket[c] -= 1;
                        bucket[c]
                    };
                    let v = *idx.add(k);
                    *sap.add(dst as usize) = v;
                    if MODE == MODE_AUX {
                        let pm = if L2R { (v & SAINT_MAX) as usize } else { *pos.add(k) as usize };
                        if (pm & aux.rm) == 0 {
                            *aux.ptr.get().add(pm >> aux.rshift) = dst + 1;
                        }
                    }
                }
            }
        });
    }

    for other in 0..threads {
        // SAFETY: finalized by the prepare job; read on the calling thread only.
        unsafe {
            let oc = ptrs.bk(other);
            for (c, b) in ind.iter_mut().enumerate().take(ALPHABET_SIZE) {
                if L2R {
                    *b += *oc.add(c);
                } else {
                    *b -= *oc.add(c);
                }
            }
        }
    }
}

/// First bucket head (next free L slot) at or after `block_end` that is still empty, capped at
/// `block_max_end` (`libsais_final_order_scan_left_to_right_8u_bucket_head`).
fn bucket_head(sa: &[i32], ind: &[i32], block_end: usize, block_max_end: usize) -> usize {
    let k = ALPHABET_SIZE;
    let mut c = ind[..k].partition_point(|&x| (x as usize) < block_end);
    while c < k && (ind[c] as usize) < block_max_end && sa[ind[c] as usize] != 0 {
        c += 1;
    }
    if c < k && (ind[c] as usize) < block_max_end { ind[c] as usize } else { block_max_end }
}

/// Parallel final induction (`libsais_induce_final_order_8u_omp`); returns the BWT primary slot.
fn induce_final_par<const MODE: u8>(
    team: &Team<'_>,
    t: &[u8],
    sa: &mut [i32],
    buckets: &mut [i32],
    aux: Aux,
    st: &mut State,
) -> i32 {
    let n = t.len();
    let threads = team.threads();
    let sap = SPtr(sa.as_mut_ptr());
    let ptrs = StatePtrs::new(st);
    let block_max = st.block_max();

    // Seed suffix `n - 1` (left-to-right cursors in `buckets[6 * 256 ..]`).
    {
        let c_last = t[n - 1] as usize;
        let mark = (u32::from(t[n - 2] < t[n - 1]) << 31) as i32;
        let dst = buckets[6 * ALPHABET_SIZE + c_last] as usize;
        buckets[6 * ALPHABET_SIZE + c_last] += 1;
        sa[dst] = ((n - 1) as i32) | mark;
        if MODE == MODE_AUX && ((n - 1) & aux.rm) == 0 {
            // SAFETY: `aux` holds `(n - 1) / r + 1` entries.
            unsafe { *aux.ptr.get().add((n - 1) >> aux.rshift) = (dst + 1) as i32 };
        }
    }

    // 1. Left-to-right.
    let mut bstart = 0usize;
    while bstart < n {
        if sa[bstart] == 0 {
            let mut b = bstart + 1;
            while b + 16 <= n && sa[b..b + 16].iter().all(|&x| x == 0) {
                b += 16;
            }
            bstart = b;
            continue;
        }
        let max_end = (bstart + block_max).min(n);
        let mut bend = bstart + 1;
        let probe_end = max_end.min(bstart + 32);
        while bend < probe_end && sa[bend] != 0 {
            bend += 1;
        }
        if bend < max_end && sa[bend] != 0 {
            bend = bucket_head(sa, &buckets[6 * ALPHABET_SIZE..7 * ALPHABET_SIZE], bend, max_end);
        }
        let ind = &mut buckets[6 * ALPHABET_SIZE..7 * ALPHABET_SIZE];
        if bend - bstart < MIN_PARALLEL_BLOCK {
            // SAFETY: sequential scan (see `final_l2r_range`).
            unsafe { final_l2r_range::<MODE>(t, sap.get(), ind.as_mut_ptr(), aux, bstart, bend) };
        } else {
            final_block_par::<MODE, true>(team, t, sap, ind, aux, bstart, bend - bstart, ptrs);
        }
        bstart = bend;
    }

    // Clear the S-type parts of the buckets (stale LMS entries) so that empty slots read as zero.
    {
        let gb: &[i32] = buckets;
        team.run(&|tid| {
            let mut c = tid;
            while c < ALPHABET_SIZE {
                let lo = gb[6 * ALPHABET_SIZE + c] as usize;
                let hi = gb[7 * ALPHABET_SIZE + c] as usize;
                if hi > lo {
                    // SAFETY: the S ranges of distinct symbols are disjoint, one thread each.
                    unsafe { std::ptr::write_bytes(sap.get().add(lo), 0, hi - lo) };
                }
                c += threads;
            }
        });
    }

    // 2. Right-to-left.
    let mut index = -1i32;
    let mut bstart = n as isize - 1;
    while bstart >= 0 {
        let i = bstart as usize;
        if sa[i] == 0 {
            index = i as i32;
            bstart -= 1;
            continue;
        }
        let max_end = (bstart - block_max as isize).max(-1);
        let mut bend = bstart - 1;
        while bend > max_end && sa[bend as usize] != 0 {
            bend -= 1;
        }
        let lo = (bend + 1) as usize;
        let size = i + 1 - lo;
        let ind = &mut buckets[7 * ALPHABET_SIZE..8 * ALPHABET_SIZE];
        if size < MIN_PARALLEL_BLOCK {
            // SAFETY: sequential scan (see `final_r2l_range`).
            let found = unsafe { final_r2l_range::<MODE>(t, sap.get(), ind.as_mut_ptr(), aux, lo, i + 1) };
            if found >= 0 {
                index = found;
            }
        } else {
            final_block_par::<MODE, false>(team, t, sap, ind, aux, lo, size, ptrs);
        }
        bstart = bend;
    }
    index
}

// ============================================================================
// Driver
// ============================================================================

/// Multi-threaded twin of `sais::sais_main_8u` (requires `t.len() >= 2`).
fn sais_main_8u_par(
    team: &Team<'_>,
    ctx: &mut Context,
    t: &[u8],
    sa: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    mode: Mode<'_>,
    sp: &mut Span,
) -> i32 {
    let n = t.len();
    let mut st = State::new(team.threads(), matches!(mode, Mode::BwtAux { .. }));
    ctx.buckets.resize(8 * ALPHABET_SIZE, 0);
    let buckets = &mut ctx.buckets[..8 * ALPHABET_SIZE];
    if crate::sysmon::enabled() {
        let bytes = st.buckets.len() * 4 + st.sym.len() * 2 + st.idx.len() * 4 + st.pos.len() * 4;
        sp.num("state_bytes", bytes as u64);
    }
    sp.phase("setup");

    let m = count_and_gather_par(team, t, sa, buckets, &mut st);
    let _k = sais::initialize_buckets_start_and_end_8u(buckets, freq);
    sp.num("lms", m as u64);
    sp.phase("classify");

    if m > 0 {
        let first_lms_suffix = sa[n - m] as usize;
        let left_suffixes_count = sais::initialize_buckets_for_lms_radix_sort_8u(t, buckets, first_lms_suffix);
        if m >= MIN_PARALLEL_N {
            radix_sort_par(team, t, sa, m, buckets, &mut st);
        } else {
            sais::radix_sort_lms_suffixes_8u(t, sa, buckets, n - m + 1, m - 1);
        }
        par_zero(team, SPtr(sa.as_mut_ptr()), n - m, m);
        sp.phase("lms_sort");

        sais::initialize_buckets_for_partial_sorting_8u(t, buckets, first_lms_suffix, left_suffixes_count);
        induce_partial_order_par(team, t, sa, buckets, first_lms_suffix, left_suffixes_count, &mut st);
        sp.phase("partial");

        let names = renumber_and_gather_par(team, sa, n, m, &mut st);
        sp.num("names", names as u64);
        sp.phase("renumber");
        if names < m {
            let saptr = sa.as_mut_ptr();
            let par = sais32::Par32::new(team);
            // SAFETY: the reduced string `T'` (values `0..names`) lives at `sa[n - m .. n]`, the
            // recursion writes `SA'` into `sa[0..m]` and uses `sa[m .. n - m]` as free space.
            unsafe {
                sais32::main_32s_entry_par(saptr.add(n - m), saptr, m as isize, names as isize, (n - 2 * m) as isize, &par);
            }
            gather_lms_par(team, t, sa, m, &st);
            reconstruct_par(team, sa, n, m);
        }
        sp.phase("recursion");
        sais::place_lms_suffixes_interval_8u(sa, n, m, buckets);
    } else {
        par_zero(team, SPtr(sa.as_mut_ptr()), 0, n);
    }
    sp.phase("place");

    let index = match mode {
        Mode::Sa => {
            let aux = Aux { ptr: SPtr(std::ptr::null_mut()), rm: 0, rshift: 0 };
            induce_final_par::<MODE_SA>(team, t, sa, buckets, aux, &mut st);
            0
        }
        Mode::Bwt => {
            let aux = Aux { ptr: SPtr(std::ptr::null_mut()), rm: 0, rshift: 0 };
            induce_final_par::<MODE_BWT>(team, t, sa, buckets, aux, &mut st)
        }
        Mode::BwtAux { r, aux } => {
            let aux = Aux { ptr: SPtr(aux.as_mut_ptr()), rm: r - 1, rshift: r.trailing_zeros() };
            induce_final_par::<MODE_AUX>(team, t, sa, buckets, aux, &mut st);
            0
        }
    };
    sp.phase("final");
    index
}

/// Parallel `copy_bwt_bytes` (`out[i] = sa[i] as u8`).
fn copy_bwt_bytes_par(team: &Team<'_>, out: &mut [u8], sa: &[i32]) {
    let n = out.len();
    if n < MIN_PARALLEL_N || team.threads() == 1 {
        sais::copy_bwt_bytes(out, sa);
        return;
    }
    let threads = team.threads();
    let op = SPtr(out.as_mut_ptr());
    team.run(&|tid| {
        let (s, sz) = block_range(n, threads, tid);
        // SAFETY: disjoint sub-ranges of `out`.
        let dst = unsafe { std::slice::from_raw_parts_mut(op.get().add(s), sz) };
        sais::copy_bwt_bytes(dst, &sa[s..s + sz]);
    });
}

/// Writes the BWT bytes around the primary slot (`primary` is 1-based).
fn emit_bwt(team: &Team<'_>, text: &[u8], out: &mut [u8], work: &[i32], primary: usize) {
    let n = text.len();
    out[0] = text[n - 1];
    copy_bwt_bytes_par(team, &mut out[1..primary], &work[0..primary - 1]);
    copy_bwt_bytes_par(team, &mut out[primary..n], &work[primary..n]);
}

// ============================================================================
// Public API
// ============================================================================

/// Multi-threaded [`crate::libsais_with_ctx`]: constructs the suffix array of `text` on up to
/// `threads` threads (`0` = [`std::thread::available_parallelism`]), and never more than 64.
///
/// The output is identical to the single-threaded one for every thread count. Inputs shorter
/// than 64 KiB, and `threads == 1`, take the single-threaded path.
///
/// # Errors
/// Returns [`Error::InvalidInput`] or [`Error::BufferTooSmall`] if `text` is too large or
/// `sa.len() < text.len()`.
pub fn libsais_par_with_ctx(
    ctx: &mut Context,
    text: &[u8],
    sa: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    threads: usize,
) -> Result<(), Error> {
    let n = text.len();
    let threads = team::resolve_threads(threads);
    if threads <= 1 || n < MIN_PARALLEL_N || n > SAINT_MAX as usize || sa.len() < n {
        return sais::libsais_with_ctx(ctx, text, sa, freq);
    }
    let mut sp = Span::start("sa_par");
    sp.num("n", n as u64);
    sp.num("threads", threads as u64);
    crate::advise_huge_pages(ctx, &mut sa[..n]);
    team::with_team(threads, |team| sais_main_8u_par(team, ctx, text, &mut sa[..n], freq, Mode::Sa, &mut sp));
    sp.finish();
    Ok(())
}

/// Multi-threaded [`crate::libsais`] (see [`libsais_par_with_ctx`]).
///
/// # Errors
/// Returns [`Error`] on invalid input or undersized buffer.
pub fn libsais_par(
    text: &[u8],
    sa: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    threads: usize,
) -> Result<(), Error> {
    let mut ctx = Context::new();
    libsais_par_with_ctx(&mut ctx, text, sa, freq, threads)
}

/// Multi-threaded [`crate::libsais_bwt_with_ctx`]: BWT of `text` into `out` on up to `threads`
/// threads (`0` = all cores, never more than 64), returning the 1-based primary index. Identical
/// output for every thread count.
///
/// # Errors
/// Returns [`Error`] on invalid input or undersized buffers (`out.len() < n` or `work.len() < n`).
pub fn libsais_bwt_par_with_ctx(
    ctx: &mut Context,
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    threads: usize,
) -> Result<i32, Error> {
    let n = text.len();
    let threads = team::resolve_threads(threads);
    if threads <= 1 || n < MIN_PARALLEL_N || n > SAINT_MAX as usize || out.len() < n || work.len() < n {
        return sais::libsais_bwt_with_ctx(ctx, text, out, work, freq);
    }
    let mut sp = Span::start("bwt_par");
    sp.num("n", n as u64);
    sp.num("threads", threads as u64);
    crate::advise_huge_pages(ctx, &mut work[..n]);
    let primary = team::with_team(threads, |team| {
        let idx0 = sais_main_8u_par(team, ctx, text, &mut work[..n], freq, Mode::Bwt, &mut sp);
        let primary = (idx0 + 1) as usize;
        emit_bwt(team, text, out, work, primary);
        sp.phase("copy");
        primary
    });
    sp.finish();
    Ok(primary as i32)
}

/// Multi-threaded [`crate::libsais_bwt`] (see [`libsais_bwt_par_with_ctx`]).
///
/// # Errors
/// Returns [`Error`] on invalid input or undersized buffers.
pub fn libsais_bwt_par(
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    threads: usize,
) -> Result<i32, Error> {
    let mut ctx = Context::new();
    libsais_bwt_par_with_ctx(&mut ctx, text, out, work, freq, threads)
}

/// Multi-threaded [`crate::libsais_bwt_aux_with_ctx`] (auxiliary indices every `r` bytes, `r` a
/// power of two `>= 2`) on up to `threads` threads (`0` = all cores, never more than 64).
/// Identical output for every thread count.
///
/// # Errors
/// Returns [`Error`] if `r` is not a power of two `>= 2` or buffers are too small.
#[allow(clippy::too_many_arguments)]
pub fn libsais_bwt_aux_par_with_ctx(
    ctx: &mut Context,
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    r: usize,
    aux: &mut [i32],
    threads: usize,
) -> Result<(), Error> {
    let n = text.len();
    let threads = team::resolve_threads(threads);
    if threads <= 1
        || n < MIN_PARALLEL_N
        || n > SAINT_MAX as usize
        || r < 2
        || !r.is_power_of_two()
        || out.len() < n
        || work.len() < n
        || aux.len() < (n - 1) / r + 1
    {
        return sais::libsais_bwt_aux_with_ctx(ctx, text, out, work, freq, r, aux);
    }
    let num_aux = (n - 1) / r + 1;
    let mut sp = Span::start("bwt_aux_par");
    sp.num("n", n as u64);
    sp.num("threads", threads as u64);
    sp.num("r", r as u64);
    crate::advise_huge_pages(ctx, &mut work[..n]);
    team::with_team(threads, |team| {
        sais_main_8u_par(
            team,
            ctx,
            text,
            &mut work[..n],
            freq,
            Mode::BwtAux { r, aux: &mut aux[..num_aux] },
            &mut sp,
        );
        let primary = aux[0] as usize;
        emit_bwt(team, text, out, work, primary);
        sp.phase("copy");
    });
    sp.finish();
    Ok(())
}

/// Multi-threaded [`crate::libsais_bwt_aux`] (see [`libsais_bwt_aux_par_with_ctx`]).
///
/// # Errors
/// Returns [`Error`] on invalid arguments or buffers.
pub fn libsais_bwt_aux_par(
    text: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&mut [i32; ALPHABET_SIZE]>,
    r: usize,
    aux: &mut [i32],
    threads: usize,
) -> Result<(), Error> {
    let mut ctx = Context::new();
    libsais_bwt_aux_par_with_ctx(&mut ctx, text, out, work, freq, r, aux, threads)
}
