//! Multi-threaded scans of the 32-bit recursion: port of the `libsais` OpenMP
//! `partial_sorting_scan_*_32s_6k_block_omp`, `partial_sorting_shift_markers_32s_6k_omp` and
//! `partial_sorting_gather_lms_suffixes_32s_4k_omp` functions.
//!
//! Only the scans that measured faster than their single-threaded version on the reference
//! machine are ported: the same block scheme applied to the 32-bit final induction, the LMS radix
//! sort and the 4k partial scans was slower than the sequential scan there (the sequential sort
//! phase of a block costs about as much as the whole sequential scan), so those stay sequential.
//!
//! An inducing scan is cut into blocks of at most `threads * 24576` suffixes. A block is
//! *gathered* in parallel into a cache (the random reads of `T`), *sorted* sequentially by the
//! calling thread (the bucket updates, plus the chains whose destination falls inside the block,
//! which are resolved in the cache), then *placed* in parallel (the random writes to `SA`). The
//! result is the same suffix array as the single-threaded scan (it is unique), and the bucket and
//! name state after each block is the state the sequential scan reaches at the same position.

use std::sync::atomic::{AtomicIsize, Ordering};

use super::{Ix, PD, SAINT_MAX, SAINT_MIN, b2, b4, sbit};
use crate::sais::{prefetch_r, prefetch_w};
use crate::team::{SPtr, Team, block_range};

/// `LIBSAIS_PER_THREAD_BLOCK_32S`: the largest block is `threads` times this.
const PER_THREAD_BLOCK: isize = 24576;
/// A block smaller than this is scanned by the calling thread alone (C: `block_size >= 16384`).
const MIN_BLOCK_THREADS: isize = 16384;

/// One cached suffix: the value to store and its destination.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Entry {
    index: i32,
    symbol: i32,
}

/// `(*cache)[i]` for an absolute suffix-array index `i` (the cache pointer is pre-biased by the
/// block start with wrapping arithmetic; the resulting address is inside the cache).
macro_rules! ce {
    ($c:expr, $i:expr) => {
        *$c.wrapping_offset(Ix::ix($i))
    };
}

/// Thread team plus the shared block cache used by the parallel 32-bit scans.
pub(crate) struct Par32<'a, 's> {
    team: &'a Team<'s>,
    threads: isize,
    cache: SPtr<Entry>,
    _buf: Vec<Entry>,
    /// Divides every size threshold (`1` in production; tests use tiny thresholds so that
    /// small inputs exercise the multi-block, multi-thread paths).
    scale: isize,
}

impl<'a, 's> Par32<'a, 's> {
    pub(crate) fn new(team: &'a Team<'s>) -> Self {
        let threads = team.threads() as isize;
        let mut buf = vec![Entry::default(); (threads * PER_THREAD_BLOCK) as usize];
        let cache = SPtr(buf.as_mut_ptr());
        Self { team, threads, cache, _buf: buf, scale: 1 }
    }

    /// The team.
    pub(super) fn team(&self) -> &'a Team<'s> {
        self.team
    }

    /// Divisor of the size thresholds (`1` in production).
    pub(super) fn scale(&self) -> isize {
        self.scale
    }

    /// C `libsais_get_scan_threads_32s(n, min_n, min_n_per_thread, threads) > 1`.
    fn parallel(&self, n: isize, min_n: isize, min_n_per_thread: isize) -> bool {
        self.threads > 1 && n >= min_n / self.scale && n / self.threads >= min_n_per_thread / self.scale
    }

    /// C `libsais_get_block_size_32s`.
    fn block_size(&self, n: isize) -> isize {
        let min = self.threads.max(8) * 8192 / self.scale;
        (n >> 3).max(min).min(self.threads * PER_THREAD_BLOCK / self.scale)
    }

    /// Runs one block `sa[bs..bs + size]`: `gather(cache, start, size)` on every thread's slice
    /// (slices are `align`-aligned), `sort(cache)` on the caller, then the parallel placement.
    ///
    /// # Safety
    /// `size <= threads * PER_THREAD_BLOCK`; `gather` touches only `sa`/cache entries of its own
    /// slice (and reads `t`); every destination left in the cache after `sort` is a distinct valid
    /// index of `sa`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn block(
        &self,
        sa: *mut i32,
        bs: isize,
        size: isize,
        align: isize,
        gather: &(dyn Fn(*mut Entry, isize, isize) + Sync),
        sort: impl FnOnce(*mut Entry),
    ) {
        let cb = SPtr(self.cache.get().wrapping_offset(-bs));
        let sa = SPtr(sa);
        let threads = if size >= MIN_BLOCK_THREADS / self.scale { self.threads } else { 1 };
        let slice = move |tid: isize| {
            let stride = (size / threads) & -align;
            let start = tid * stride;
            (bs + start, if tid < threads - 1 { stride } else { size - start })
        };
        if threads == 1 {
            gather(cb.get(), bs, size);
            sort(cb.get());
            // SAFETY: forwarded from this function's contract.
            unsafe { place(sa.get(), cb.get(), bs, size) };
            return;
        }
        self.team.run(&|tid| {
            let (s, z) = slice(tid as isize);
            gather(cb.get(), s, z);
        });
        sort(cb.get());
        self.team.run(&|tid| {
            let (s, z) = slice(tid as isize);
            // SAFETY: destinations are distinct (each suffix has one slot), so the threads write
            // disjoint `sa` entries; the cache is only read.
            unsafe { place(sa.get(), cb.get(), s, z) };
        });
    }

    // ------------------------------------------------------------------------------------------
    // Partial sorting, 6k layout
    // ------------------------------------------------------------------------------------------

    /// Parallel `partial_sorting_scan_left_to_right_32s_6k_omp`.
    ///
    /// # Safety
    /// Same contract as the sequential scan.
    pub(super) unsafe fn partial_l2r_6k(
        &self,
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
            if !self.parallel(left_suffixes_count, 1 << 20, 32768) {
                return super::partial_sorting_scan_left_to_right_32s_6k(t, sa, buckets, d, 0, left_suffixes_count);
            }
            let (tp, sp) = (SPtr(t.cast_mut()), SPtr(sa));
            let mut bs = 0;
            while bs < left_suffixes_count {
                let be = (bs + self.block_size(n)).min(left_suffixes_count);
                self.block(
                    sa,
                    bs,
                    be - bs,
                    16,
                    &|c, s, z| {
                        let (t, sa) = (tp.get().cast_const(), sp.get());
                        // SAFETY: scanned entries are suffixes `>= 2` (or empty slots that the
                        // sort refills before use); cache slots `s..s + z` are ours.
                        {
                            for i in s..s + z {
                                pfr!(sa, i + 2 * PD);
                                let q = at!(sa, (i + PD).min(s + z - 1)) & SAINT_MAX;
                                pfr!(t, q - 2);
                                let p = at!(sa, i);
                                let pm = p & SAINT_MAX;
                                let symbol = if pm != 0 {
                                    b4(at!(t, pm - 1), isize::from(at!(t, pm - 2) >= at!(t, pm - 1))) as i32
                                } else {
                                    0
                                };
                                ce!(c, i) = Entry { index: p, symbol };
                            }
                        }
                    },
                    |c| {
                        // SAFETY: sequential partial-sorting step on cached entries.
                        {
                            for i in bs..be {
                                pfw!(buckets, ce!(c, (i + PD).min(be - 1)).symbol);
                                let e = ce!(c, i);
                                d += i32::from(e.index < 0);
                                let bv = buckets.offset(e.symbol.ix());
                                let dst = *bv;
                                *bv = dst + 1;
                                let idx = e.index.wrapping_sub(1) | sbit(*bv.add(2) != d);
                                *bv.add(2) = d;
                                ce!(c, i) = Entry { index: idx, symbol: dst };
                                if (dst as isize) < be {
                                    let q = idx & SAINT_MAX;
                                    let symbol = b4(at!(t, q - 1), isize::from(at!(t, q - 2) >= at!(t, q - 1))) as i32;
                                    ce!(c, dst) = Entry { index: idx, symbol };
                                }
                            }
                        }
                    },
                );
                bs = be;
            }
            d
        }
    }

    /// Parallel `partial_sorting_shift_markers_32s_6k` (one bucket per thread, round robin).
    ///
    /// # Safety
    /// Same contract as the sequential function.
    pub(super) unsafe fn shift_markers_6k(&self, sa: *mut i32, k: isize, buckets: *const i32) {
        // SAFETY: see function contract.
        unsafe {
            if self.threads == 1 || k < 65536 / self.scale {
                super::partial_sorting_shift_markers_32s_6k(sa, k, buckets);
                return;
            }
            let (sp, bp) = (SPtr(sa), SPtr(buckets.cast_mut()));
            let threads = self.threads;
            self.team.run(&|tid| {
                let (sa, buckets) = (sp.get(), bp.get().cast_const());
                let temp = buckets.wrapping_offset(4 * k);
                let mut c = k - 1 - tid as isize;
                while c >= 1 {
                    // SAFETY: bucket `c` owns `sa[temp[2(c-1)]..buckets[4c])`; the ranges of
                    // different buckets are disjoint, so threads never share an entry.
                    {
                        let mut s = SAINT_MIN;
                        let mut i = at!(buckets, b4(c, 0)) as isize - 1;
                        let j = at!(temp, b2(c - 1, 0)) as isize;
                        while i >= j {
                            let p = at!(sa, i);
                            at!(sa, i) = p ^ ((p ^ s) & SAINT_MIN);
                            s = p;
                            i -= 1;
                        }
                    }
                    c -= threads;
                }
            });
        }
    }

    /// Parallel `partial_sorting_scan_right_to_left_32s_6k_omp`.
    ///
    /// # Safety
    /// Same contract as the sequential scan.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn partial_r2l_6k(
        &self,
        t: *const i32,
        sa: *mut i32,
        n: isize,
        buckets: *mut i32,
        first_lms_suffix: isize,
        left_suffixes_count: isize,
        mut d: i32,
    ) -> i32 {
        // SAFETY: see function contract.
        unsafe {
            let scan_start = left_suffixes_count + 1;
            let scan_end = n - first_lms_suffix;
            if !self.parallel(scan_end - scan_start, 1 << 20, 32768) {
                return super::partial_sorting_scan_right_to_left_32s_6k(
                    t,
                    sa,
                    buckets,
                    d,
                    scan_start,
                    scan_end - scan_start,
                );
            }
            let (tp, sp) = (SPtr(t.cast_mut()), SPtr(sa));
            let mut top = scan_end - 1;
            while top >= scan_start {
                let low = (top - self.block_size(n)).max(scan_start - 1);
                let (bs, be) = (low + 1, top + 1);
                self.block(
                    sa,
                    bs,
                    be - bs,
                    16,
                    &|c, s, z| {
                        let (t, sa) = (tp.get().cast_const(), sp.get());
                        // SAFETY: as in `partial_l2r_6k`.
                        {
                            for i in s..s + z {
                                pfr!(sa, i + 2 * PD);
                                let q = at!(sa, (i + PD).min(s + z - 1)) & SAINT_MAX;
                                pfr!(t, q - 2);
                                let p = at!(sa, i);
                                let pm = p & SAINT_MAX;
                                let symbol = if pm != 0 {
                                    b4(at!(t, pm - 1), isize::from(at!(t, pm - 2) > at!(t, pm - 1))) as i32
                                } else {
                                    0
                                };
                                ce!(c, i) = Entry { index: p, symbol };
                            }
                        }
                    },
                    |c| {
                        // SAFETY: sequential partial-sorting step on cached entries.
                        {
                            let mut i = be - 1;
                            while i >= bs {
                                pfw!(buckets, ce!(c, (i - PD).max(bs)).symbol);
                                let e = ce!(c, i);
                                d += i32::from(e.index < 0);
                                let bv = buckets.offset(e.symbol.ix());
                                let dst = *bv - 1;
                                *bv = dst;
                                let idx = e.index.wrapping_sub(1) | sbit(*bv.add(2) != d);
                                *bv.add(2) = d;
                                ce!(c, i) = Entry { index: idx, symbol: dst };
                                if dst as isize >= bs {
                                    let q = idx & SAINT_MAX;
                                    let symbol = b4(at!(t, q - 1), isize::from(at!(t, q - 2) > at!(t, q - 1))) as i32;
                                    ce!(c, dst) = Entry { index: idx, symbol };
                                }
                                i -= 1;
                            }
                        }
                    },
                );
                top = low;
            }
            d
        }
    }

    // ------------------------------------------------------------------------------------------
    // Partial sorting, 4k layout
    // ------------------------------------------------------------------------------------------

    /// Parallel `partial_sorting_gather_lms_suffixes_32s_4k_omp`: every thread compacts its
    /// slice in place, then the caller moves the slices together.
    ///
    /// # Safety
    /// `sa[0..n]` valid.
    pub(super) unsafe fn gather_lms_4k(&self, sa: *mut i32, n: isize) {
        // SAFETY: see function contract.
        unsafe {
            if self.threads == 1 || n < 65536 / self.scale {
                super::partial_sorting_gather_lms_suffixes_32s_4k(sa, n);
                return;
            }
            let threads = self.threads as usize;
            let counts: Vec<std::sync::atomic::AtomicIsize> =
                (0..threads).map(|_| std::sync::atomic::AtomicIsize::new(0)).collect();
            let sp = SPtr(sa);
            self.team.run(&|tid| {
                let (s, z) = crate::team::block_range(n as usize, threads, tid);
                // SAFETY: each thread compacts only its own slice `sa[s..s + z]`.
                let l = { super::partial_sorting_gather_lms_suffixes_32s_4k(sp.get().add(s), z as isize) };
                counts[tid].store(l, std::sync::atomic::Ordering::Relaxed);
            });
            let mut position = 0usize;
            for (tid, count) in counts.iter().enumerate() {
                let count = count.load(std::sync::atomic::Ordering::Relaxed) as usize;
                let (s, _) = crate::team::block_range(n as usize, threads, tid);
                if tid > 0 && count > 0 {
                    std::ptr::copy(sa.add(s), sa.add(position), count);
                }
                position += count;
            }
        }
    }

    // ------------------------------------------------------------------------------------------
    // Counting, renaming, compaction and reconstruction: the C `*_omp` block splits
    // ------------------------------------------------------------------------------------------

    /// C `threads > 1 && len >= min`: whether a pass over `len` entries is split over the team.
    fn split(&self, len: isize, min: isize) -> bool {
        self.threads > 1 && len >= min / self.scale
    }

    /// Runs `f(tid, start, end)` on every thread for its block of `0..len` (C `omp_block_*`:
    /// strides are multiples of 16 and the last thread takes the rest); returns the results.
    fn per_block(&self, len: isize, f: &(dyn Fn(usize, isize, isize) -> isize + Sync)) -> Vec<isize> {
        let threads = self.threads as usize;
        let out: Vec<AtomicIsize> = (0..threads).map(|_| AtomicIsize::new(0)).collect();
        self.team.run(&|tid| {
            let (s, z) = block_range(len as usize, threads, tid);
            out[tid].store(f(tid, s as isize, (s + z) as isize), Ordering::Relaxed);
        });
        out.into_iter().map(AtomicIsize::into_inner).collect()
    }

    /// Exclusive prefix sums of `counts`, starting at `base`.
    fn starts(counts: &[isize], base: isize) -> Vec<isize> {
        counts
            .iter()
            .scan(base, |acc, &c| {
                let s = *acc;
                *acc += c;
                Some(s)
            })
            .collect()
    }

    /// Runs `a` on thread 0 and `b` on thread 1 (C `*_nofs_omp`: one thread counts the buckets
    /// while another gathers the LMS suffixes).
    fn pair(&self, a: &(dyn Fn() + Sync), b: &(dyn Fn() + Sync)) {
        self.team.run(&|tid| match tid {
            0 => a(),
            1 => b(),
            _ => {}
        });
    }

    /// Parallel `count_and_gather_lms_suffixes_32s_4k_nofs_omp`.
    ///
    /// # Safety
    /// As `count_and_gather_lms_suffixes_32s_4k`; `buckets` and `t` do not overlap `sa[0..n]`.
    pub(super) unsafe fn count_and_gather_4k(
        &self,
        t: *const i32,
        sa: *mut i32,
        n: isize,
        k: isize,
        buckets: *mut i32,
    ) -> isize {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(n, 65536) {
                return super::count_and_gather_lms_suffixes_32s_4k(t, sa, n, k, buckets);
            }
            let (tp, sp, bp) = (SPtr(t.cast_mut()), SPtr(sa), SPtr(buckets));
            let m = AtomicIsize::new(0);
            self.pair(
                // SAFETY: reads `t` and writes only `buckets`, which the other thread does not touch.
                &|| super::count_lms_suffixes_32s_4k(tp.get(), n, k, bp.get()),
                // SAFETY: reads `t` and writes only `sa[0..n]`.
                &|| m.store(super::gather_lms_suffixes_32s(tp.get(), sp.get(), n), Ordering::Relaxed),
            );
            m.into_inner()
        }
    }

    /// Parallel `count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp`.
    ///
    /// # Safety
    /// As `count_and_gather_compacted_lms_suffixes_32s_2k`; `buckets` and `t` do not overlap
    /// `sa[0..n]`.
    pub(super) unsafe fn count_and_gather_compacted_2k(
        &self,
        t: *const i32,
        sa: *mut i32,
        n: isize,
        k: isize,
        buckets: *mut i32,
    ) {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(n, 65536) {
                super::count_and_gather_compacted_lms_suffixes_32s_2k(t, sa, n, k, buckets);
                return;
            }
            let (tp, sp, bp) = (SPtr(t.cast_mut()), SPtr(sa), SPtr(buckets));
            self.pair(
                // SAFETY: reads `t` and writes only `buckets`, which the other thread does not touch.
                &|| super::count_compacted_lms_suffixes_32s_2k(tp.get(), n, k, bp.get()),
                // SAFETY: reads `t` and writes only `sa[0..n]`.
                &|| {
                    super::gather_compacted_lms_suffixes_32s(tp.get(), sp.get(), n);
                },
            );
        }
    }

    /// `count_lms_suffixes_32s_2k` and `gather_lms_suffixes_32s` on two threads.
    ///
    /// # Safety
    /// As the two sequential functions; `buckets` and `t` do not overlap `sa[0..n]`.
    pub(super) unsafe fn count_2k_and_gather(&self, t: *const i32, sa: *mut i32, n: isize, k: isize, buckets: *mut i32) {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(n, 65536) {
                super::count_lms_suffixes_32s_2k(t, n, k, buckets);
                super::gather_lms_suffixes_32s(t, sa, n);
                return;
            }
            let (tp, sp, bp) = (SPtr(t.cast_mut()), SPtr(sa), SPtr(buckets));
            self.pair(
                // SAFETY: reads `t` and writes only `buckets`, which the other thread does not touch.
                &|| super::count_lms_suffixes_32s_2k(tp.get(), n, k, bp.get()),
                // SAFETY: reads `t` and writes only `sa[0..n]`.
                &|| {
                    super::gather_lms_suffixes_32s(tp.get(), sp.get(), n);
                },
            );
        }
    }

    /// Parallel `renumber_distinct_lms_suffixes_32s_4k_omp`, returning the next name. Every block
    /// starts from the original value of the entry before it, so the names and marks are exactly
    /// those of the single pass.
    ///
    /// # Safety
    /// As `renumber_distinct_lms_suffixes_32s_4k` on `sa[0..m]`.
    pub(super) unsafe fn renumber_distinct_4k(&self, sa: *mut i32, m: isize) -> i32 {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(m, 65536) {
                return super::renumber_distinct_lms_suffixes_32s_4k(sa, m, 1, 0, 0, m);
            }
            let sp = SPtr(sa);
            // SAFETY (closure): the counting pass only reads.
            let counts = self.per_block(m, &|_, s, e| super::count_negative_marked(sp.get(), s, e));
            let names = Self::starts(&counts, 1);
            let threads = self.threads as usize;
            let prev: Vec<i32> = (0..threads)
                .map(|tid| {
                    let (s, _) = block_range(m as usize, threads, tid);
                    if s > 0 { *sa.add(s - 1) } else { 0 }
                })
                .collect();
            self.per_block(m, &|tid, s, e| {
                // SAFETY: a thread rewrites its own block of `sa[0..m]` and the name slots
                // `sa[m + (p >> 1)]` of its own suffixes (distinct, as LMS positions are never
                // adjacent).
                super::renumber_distinct_lms_suffixes_32s_4k(sp.get(), m, names[tid] as i32, prev[tid], s, e);
                0
            });
            (1 + counts.iter().sum::<isize>()) as i32
        }
    }

    /// Parallel `renumber_unique_and_nonunique_lms_suffixes_32s_omp`, returning the number of
    /// unique suffixes.
    ///
    /// # Safety
    /// As `renumber_unique_and_nonunique_lms_suffixes_32s` on `sa[0..m]`.
    pub(super) unsafe fn renumber_unique_and_nonunique(&self, t: *mut i32, sa: *mut i32, m: isize) -> i32 {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(m, 65536) {
                return super::renumber_unique_and_nonunique_lms_suffixes_32s(t, sa, m, 0, 0, m);
            }
            let (tp, sp) = (SPtr(t), SPtr(sa));
            // SAFETY (closure): the counting pass only reads.
            let counts = self.per_block(m, &|_, s, e| super::count_unique_suffixes(sp.get(), m, s, e));
            let firsts = Self::starts(&counts, 0);
            self.per_block(m, &|tid, s, e| {
                // SAFETY: a thread writes only the name slots `sa[m + (p >> 1)]` and the symbols
                // `t[p]` of the suffixes `p` of its own block (distinct across blocks).
                super::renumber_unique_and_nonunique_lms_suffixes_32s(tp.get(), sp.get(), m, firsts[tid] as i32, s, e);
                0
            });
            counts.iter().sum::<isize>() as i32
        }
    }

    /// Parallel `compact_unique_and_nonunique_lms_suffixes_32s_omp` without its final move of the
    /// unique ranks: every thread splits its block of names into its own scratch space (the ranks
    /// to `sa[m + n/2 ..]`, the names in place), then the caller concatenates the pieces.
    ///
    /// # Safety
    /// As `compact_unique_and_nonunique_lms_suffixes_32s` on the whole range; `sa[0..n + fs]` valid.
    pub(super) unsafe fn compact_unique_and_nonunique(&self, sa: *mut i32, n: isize, m: isize, fs: isize) {
        // SAFETY: see function contract.
        unsafe {
            let half = n >> 1;
            if !(self.split(n, 131072) && m < fs) {
                let (mut l, mut r) = (m, n + fs);
                super::compact_unique_and_nonunique_lms_suffixes_32s(sa, m, &mut l, &mut r, 0, half);
                return;
            }
            let threads = self.threads as usize;
            let sp = SPtr(sa);
            let ls: Vec<AtomicIsize> = (0..threads).map(|_| AtomicIsize::new(0)).collect();
            let rs: Vec<AtomicIsize> = (0..threads).map(|_| AtomicIsize::new(0)).collect();
            self.team.run(&|tid| {
                let (s, z) = block_range(half as usize, threads, tid);
                let (s, e) = (s as isize, (s + z) as isize);
                let (mut l, mut r) = (m + half + e, m + e);
                // SAFETY: the thread reads its block `sa[m + s .. m + e]`, stores the names back
                // into it (never below the read position) and the ranks into
                // `sa[m + half + s .. m + half + e]`, which ends inside `sa[0 .. n + fs]` as `m < fs`.
                super::compact_unique_and_nonunique_lms_suffixes_32s(sp.get(), m, &mut l, &mut r, s, e);
                ls[tid].store(l, Ordering::Relaxed);
                rs[tid].store(r, Ordering::Relaxed);
            });
            let block_end = |tid: usize| {
                let (s, z) = block_range(half as usize, threads, tid);
                (s + z) as isize
            };
            // Ranks: below `m`, last block first (the scratch space is above `m + half`).
            let mut position = m;
            for (tid, l) in ls.iter().enumerate().rev() {
                let l = l.load(Ordering::Relaxed);
                let count = m + half + block_end(tid) - l;
                if count > 0 {
                    position -= count;
                    std::ptr::copy(sa.offset(l), sa.offset(position), count as usize);
                }
            }
            // Names: at the end of `sa[0 .. n + fs]`, above every block (`n + fs - m > m + half`).
            let mut position = n + fs;
            for (tid, r) in rs.iter().enumerate().rev() {
                let r = r.load(Ordering::Relaxed);
                let count = m + block_end(tid) - r;
                if count > 0 {
                    position -= count;
                    std::ptr::copy(sa.offset(r), sa.offset(position), count as usize);
                }
            }
        }
    }

    /// Parallel `merge_unique_lms_suffixes_32s_omp`: every thread counts the marked symbols of its
    /// block of `t`, then stores its unique suffixes from its first rank on.
    ///
    /// # Safety
    /// As `merge_unique_lms_suffixes_32s` on `t[0..n]`.
    pub(super) unsafe fn merge_unique(&self, t: *mut i32, sa: *mut i32, n: isize, m: isize) {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(n, 65536) {
                super::merge_unique_lms_suffixes_32s(t, sa, n, m, 0, 0, n);
                return;
            }
            let (tp, sp) = (SPtr(t), SPtr(sa));
            // SAFETY (closure): the counting pass only reads.
            let counts = self.per_block(n, &|_, s, e| super::count_negative_marked(tp.get(), s, e));
            let firsts = Self::starts(&counts, 0);
            self.per_block(n, &|tid, s, e| {
                // SAFETY: a thread clears the marks of its own block of `t` and stores its suffixes
                // at their distinct ranks in `sa[0..m]`; the ranks are read from `sa[n - m - 1 ..]`,
                // which nobody writes (`m <= n - m - 1`).
                super::merge_unique_lms_suffixes_32s(tp.get(), sp.get(), n, m, firsts[tid], s, e);
                0
            });
        }
    }

    /// Parallel `merge_nonunique_lms_suffixes_32s_omp`.
    ///
    /// # Safety
    /// As `merge_nonunique_lms_suffixes_32s` on `sa[0..m]`.
    pub(super) unsafe fn merge_nonunique(&self, sa: *mut i32, n: isize, m: isize, f: isize) {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(m, 65536) {
                super::merge_nonunique_lms_suffixes_32s(sa, n, m, f, 0, m);
                return;
            }
            let sp = SPtr(sa);
            // SAFETY (closure): the counting pass only reads.
            let counts = self.per_block(m, &|_, s, e| super::count_zero_marked(sp.get(), s, e));
            let firsts = Self::starts(&counts, f);
            self.per_block(m, &|tid, s, e| {
                // SAFETY: a thread fills the empty slots of its own block of `sa[0..m]` from
                // `sa[n - m - 1 + f ..]`, which nobody writes (`m <= n - m - 1`).
                super::merge_nonunique_lms_suffixes_32s(sp.get(), n, m, firsts[tid], s, e);
                0
            });
        }
    }

    /// Parallel `reconstruct_lms_suffixes_omp`.
    ///
    /// # Safety
    /// As `reconstruct_lms_suffixes`.
    pub(super) unsafe fn reconstruct(&self, sa: *mut i32, n: isize, m: isize) {
        // SAFETY: see function contract.
        unsafe {
            if !self.split(m, 65536) {
                super::reconstruct_lms_suffixes(sa, n, m);
                return;
            }
            let sp = SPtr(sa);
            self.per_block(m, &|_, s, e| {
                // SAFETY: a thread rewrites its own block of `sa[0..m]` from `sa[n - m .. n]`,
                // which nobody writes (`m <= n - m`).
                super::reconstruct_lms_suffixes_block(sp.get(), n, m, s, e);
                0
            });
        }
    }
}

/// Stores every cached entry of `start..start + size` at its destination.
///
/// # Safety
/// Non-negative destinations are valid `sa` indices not written concurrently by another thread.
unsafe fn place(sa: *mut i32, c: *mut Entry, start: isize, size: isize) {
    // SAFETY: see function contract.
    unsafe {
        let end = start + size;
        for i in start..end {
            if i + PD < end {
                let s = ce!(c, i + PD).symbol;
                pfw!(sa, s.max(0));
            }
            let e = ce!(c, i);
            at!(sa, e.symbol) = e.index;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Par32;
    use crate::sais32::{main_32s_entry, main_32s_entry_par};
    use crate::team::with_team;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    /// Random strings over `0..k` with long repeats, so that the recursion goes several levels deep.
    fn text(n: usize, k: usize, seed: u64) -> Vec<i32> {
        let mut st = seed;
        let mut t = Vec::with_capacity(n);
        while t.len() < n {
            if t.len() > 16 && lcg(&mut st).is_multiple_of(3) {
                let len = (lcg(&mut st) as usize % 200 + 1).min(n - t.len());
                let from = lcg(&mut st) as usize % (t.len() - 1);
                for j in 0..len {
                    t.push(t[(from + j) % t.len()]);
                }
            } else {
                t.push((lcg(&mut st) % k as u64) as i32);
            }
        }
        t.truncate(n);
        t
    }

    /// The block-parallel 32-bit scans (thresholds divided by 1024, so blocks of a few hundred
    /// suffixes with in-block chains, block borders and idle threads) give the sequential result.
    #[test]
    fn par_recursion_matches_sequential() {
        for (n, k, fs) in [
            (3000, 4, 3000),
            (20_011, 3, 20_011),
            (40_000, 2, 40_000),
            (40_000, 64, 80_000),
            (50_000, 2000, 50_000),
            (30_000, 1000, 5000),
            (9001, 9001, 0),
        ] {
            let t = text(n, k, (n * 31 + k) as u64);
            let mut seq_t = t.clone();
            let mut seq_sa = vec![0i32; n + fs];
            // SAFETY: `t` values are in `0..k`, `sa` has `n + fs` entries, `n >= 2`.
            unsafe { main_32s_entry(seq_t.as_mut_ptr(), seq_sa.as_mut_ptr(), n as isize, k as isize, fs as isize) };
            for threads in [2, 3, 4, 8] {
                let mut par_t = t.clone();
                let mut par_sa = vec![0i32; n + fs];
                with_team(threads, |team| {
                    let mut par = Par32::new(team);
                    par.scale = 1024;
                    // SAFETY: as above.
                    unsafe {
                        main_32s_entry_par(
                            par_t.as_mut_ptr(),
                            par_sa.as_mut_ptr(),
                            n as isize,
                            k as isize,
                            fs as isize,
                            &par,
                        );
                    }
                });
                assert!(par_sa[..n] == seq_sa[..n], "n={n} k={k} fs={fs} threads={threads}");
                assert_eq!(par_t, t, "text restored");
            }
        }
    }
}
