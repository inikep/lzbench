//! AVX2 64-position L/S suffix classification for the 8-bit LMS counting / gathering passes
//! (port of `libsais_classify_suffixes_8u`, `libsais_index_buckets_8u` and
//! `libsais_store_lms_suffixes` from `libsais` 2.12.3).
//!
//! Types are computed for 64 positions at once with the carry-propagation identity
//! `types = ge ^ (eq & (ge + gt + f0))` on bit-reversed masks (bit `j` <-> position `i - j`),
//! which removes the serial `f0 -> f1` dependency chain of the scalar loop.

use std::arch::x86_64::{
    __m128i, __m256i, _mm_loadl_epi64, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_cvtepu8_epi32,
    _mm256_loadu_si256, _mm256_max_epu8, _mm256_movemask_epi8, _mm256_permute2x128_si256,
    _mm256_set1_epi8, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_setr_epi8, _mm256_shuffle_epi8,
    _mm256_storeu_si256, _mm256_sub_epi8, _mm256_sub_epi32, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
};

use crate::sais::prefetch_r;

const ALPHABET_SIZE: usize = 256;

/// Minimum distance (in `SA` slots) the LMS cursor must keep from protected data: one block can
/// emit at most 32 LMS suffixes and each 8-lane store writes up to 7 slots below the cursor.
const LMS_MARGIN: usize = 40;

/// `LMS_LANES[b]`: lane 0 = `popcount(b)`; lane `7 - s` = `1 + index` of the `s`-th set bit of `b`
/// (so lane 0 also equals `8` when all eight bits are set).
static LMS_LANES: [[u8; 8]; 256] = build_lms_lanes();

const fn build_lms_lanes() -> [[u8; 8]; 256] {
    let mut table = [[0u8; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut count = 0usize;
        let mut k = 0usize;
        while k < 8 {
            if (b >> k) & 1 == 1 {
                table[b][7 - count] = (k + 1) as u8;
                count += 1;
            }
            k += 1;
        }
        table[b][0] = count as u8;
        b += 1;
    }
    table
}

/// Reverses the 32 bytes of `v`.
#[inline]
#[target_feature(enable = "avx2")]
fn reverse32(v: __m256i) -> __m256i {
    let rev = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3,
        2, 1, 0,
    );
    _mm256_shuffle_epi8(_mm256_permute2x128_si256::<1>(v, v), rev)
}

/// Expands bit `k` of `mask` into byte `k` (`0xFF` / `0x00`).
#[inline]
#[target_feature(enable = "avx2")]
fn expand_mask(mask: u32) -> __m256i {
    let select = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let weights = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let v = _mm256_shuffle_epi8(_mm256_set1_epi32(mask as i32), select);
    _mm256_cmpeq_epi8(_mm256_and_si256(v, weights), weights)
}

/// Classifies positions `i - 63 ..= i` (bit `j` <-> position `i - j`, `1` = L-type) given the type
/// `f0` of position `i + 1`. Also returns the symbols in the same reversed order
/// (`.1` = positions `i ..= i - 31`, `.2` = positions `i - 32 ..= i - 63`).
///
/// # Safety
/// `t[i - 63 ..= i + 1]` must be readable.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn classify64(t: *const u8, i: usize, f0: u64) -> (u64, __m256i, __m256i) {
    // SAFETY: the caller guarantees `t[i - 63 ..= i + 1]` is readable (unaligned loads).
    let (a0, a1, b0, b1) = unsafe {
        let lo = t.add(i - 63);
        (
            _mm256_loadu_si256(lo as *const __m256i),
            _mm256_loadu_si256(lo.add(32) as *const __m256i),
            _mm256_loadu_si256(lo.add(1) as *const __m256i),
            _mm256_loadu_si256(lo.add(33) as *const __m256i),
        )
    };
    // Reversed: byte `k` of `r1` <-> position `i - k`, byte `k` of `r0` <-> position `i - 32 - k`.
    let (r1, n1) = (reverse32(a1), reverse32(b1));
    let (r0, n0) = (reverse32(a0), reverse32(b0));
    let ge = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(r1, n1), r1)) as u32)
        | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(r0, n0), r0)) as u32) << 32);
    let eq = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r1, n1)) as u32)
        | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, n0)) as u32) << 32);
    let gt = ge ^ eq;
    (ge ^ (eq & ge.wrapping_add(gt).wrapping_add(f0)), r1, r0)
}

/// Writes the LMS positions flagged in `lms` (bit `j` <-> position `i - j`) downwards from `sa[m]`
/// with 8-lane stores; returns the new cursor.
///
/// # Safety
/// `sa[m - 7 - 32 ..= m]` must be writable (stores touch up to 7 slots below the cursor).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_lms_suffixes(sa: *mut i32, mut m: usize, i: usize, mut lms: u64) -> usize {
    let mut base = _mm256_set1_epi32((i + 1) as i32);
    let eight = _mm256_set1_epi32(8);
    for _ in 0..8 {
        let lanes = &LMS_LANES[(lms & 0xff) as usize];
        // SAFETY: `lanes` is an 8-byte table row; `sa[m - 7 ..= m]` is writable per the contract.
        unsafe {
            let offsets = _mm256_cvtepu8_epi32(_mm_loadl_epi64(lanes.as_ptr() as *const __m128i));
            _mm256_storeu_si256(sa.add(m - 7) as *mut __m256i, _mm256_sub_epi32(base, offsets));
        }
        base = _mm256_sub_epi32(base, eight);
        m -= lanes[0] as usize;
        lms >>= 8;
    }
    m
}

/// AVX2 `count_and_gather_lms_suffixes_8u`: fills `buckets[0..1024]` with the (symbol, type pair)
/// histogram and gathers all LMS positions into `sa[n - m .. n]`; returns `m`.
#[target_feature(enable = "avx2,popcnt,bmi1")]
pub(crate) fn count_and_gather_lms_suffixes_8u_avx2(t: &[u8], sa: &mut [i32], buckets: &mut [i32]) -> usize {
    let n = t.len();
    assert!(n >= 2 && sa.len() >= n && buckets.len() >= 4 * ALPHABET_SIZE);
    buckets[..4 * ALPHABET_SIZE].fill(0);
    let mut hist = [[0i32; 4 * ALPHABET_SIZE]; 4];
    let mut index = [0u16; 64];

    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let mut m = n - 1;
    let mut c0 = t[n - 1] as usize;
    let mut f0 = 1u64;
    let mut i = n as isize - 2;

    let two = _mm256_set1_epi8(2);
    while i >= 63 && m >= LMS_MARGIN {
        let iu = i as usize;
        prefetch_r(tptr.wrapping_sub(256).wrapping_add(iu));
        // SAFETY: `iu >= 63` and `iu + 1 <= n - 1`.
        let (types, r1, r0) = unsafe { classify64(tptr, iu, f0) };

        // Position `i + 1` (its left neighbour `i` is bit 0).
        let f1 = types & 1;
        // SAFETY: `m < n`.
        unsafe { *saptr.add(m) = (iu + 1) as i32 };
        m -= (f1 & !f0) as usize;
        buckets[(c0 << 2) + (f0 + f0 + f1) as usize] += 1;

        // Positions `i ..= i - 62`: index = symbol + 256 * (2 * type + type of left neighbour).
        let pred = types >> 1;
        let pair1 = _mm256_sub_epi8(_mm256_and_si256(expand_mask(types as u32), two), expand_mask(pred as u32));
        let pair0 = _mm256_sub_epi8(
            _mm256_and_si256(expand_mask((types >> 32) as u32), two),
            expand_mask((pred >> 32) as u32),
        );
        // SAFETY: `index` has 64 `u16` slots = 4 x 32 bytes.
        unsafe {
            let ip = index.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(ip, _mm256_unpacklo_epi8(r1, pair1));
            _mm256_storeu_si256(ip.add(1), _mm256_unpackhi_epi8(r1, pair1));
            _mm256_storeu_si256(ip.add(2), _mm256_unpacklo_epi8(r0, pair0));
            _mm256_storeu_si256(ip.add(3), _mm256_unpackhi_epi8(r0, pair0));
        }
        // Slot 63 is position `i - 63`, finalized as `i + 1` of the next block.
        // SAFETY: every index is `symbol + 256 * pair` with `pair <= 3`, i.e. `< 1024`.
        unsafe {
            let h = hist.as_mut_ptr() as *mut i32;
            let ix = index.as_ptr();
            for q in (0..60).step_by(4) {
                *h.add(*ix.add(q) as usize) += 1;
                *h.add(1024 + *ix.add(q + 1) as usize) += 1;
                *h.add(2048 + *ix.add(q + 2) as usize) += 1;
                *h.add(3072 + *ix.add(q + 3) as usize) += 1;
            }
            *h.add(*ix.add(60) as usize) += 1;
            *h.add(1024 + *ix.add(61) as usize) += 1;
            *h.add(2048 + *ix.add(62) as usize) += 1;
        }

        // SAFETY: `m >= LMS_MARGIN` and `sa[0..m]` is free scratch during this pass.
        m = unsafe { store_lms_suffixes(saptr, m, iu, !types & pred) };

        c0 = t[iu - 63] as usize;
        f0 = types >> 63;
        i -= 64;
    }

    while i >= 0 {
        let iu = i as usize;
        let c1 = c0;
        c0 = t[iu] as usize;
        let f1 = f0;
        f0 = u64::from(c0 + (f1 as usize) > c1);
        sa[m] = (iu + 1) as i32;
        m -= (f0 & !f1) as usize;
        buckets[(c1 << 2) + (f1 + f1 + f0) as usize] += 1;
        i -= 1;
    }
    buckets[(c0 << 2) + (f0 + f0) as usize] += 1;

    for j in 0..4 * ALPHABET_SIZE {
        buckets[((j % ALPHABET_SIZE) << 2) + j / ALPHABET_SIZE] += hist[0][j] + hist[1][j] + hist[2][j] + hist[3][j];
    }
    (n - 1) - m
}

/// AVX2 `gather_lms_suffixes_8u`: re-gathers the LMS positions into `sa[n - m .. n]` while never
/// writing below `protect` (the recursion output living in `sa[0..protect]`); returns `m`.
#[target_feature(enable = "avx2,popcnt,bmi1")]
pub(crate) fn gather_lms_suffixes_8u_avx2(t: &[u8], sa: &mut [i32], protect: usize) -> usize {
    let n = t.len();
    assert!(n >= 2 && sa.len() >= n);
    let tptr = t.as_ptr();
    let saptr = sa.as_mut_ptr();
    let bound = protect.max(n.div_ceil(2)) + LMS_MARGIN;
    let mut m = n - 1;
    let mut c0 = t[n - 1] as usize;
    let mut f0 = 1u64;
    let mut i = n as isize - 2;

    while i >= 63 && m >= bound {
        let iu = i as usize;
        prefetch_r(tptr.wrapping_sub(256).wrapping_add(iu));
        // SAFETY: `iu >= 63` and `iu + 1 <= n - 1`.
        let (types, _, _) = unsafe { classify64(tptr, iu, f0) };
        let f1 = types & 1;
        // SAFETY: `m < n`.
        unsafe { *saptr.add(m) = (iu + 1) as i32 };
        m -= (f1 & !f0) as usize;
        // SAFETY: `m >= bound`, so the 8-lane stores stay above `protect`.
        m = unsafe { store_lms_suffixes(saptr, m, iu, !types & (types >> 1)) };
        c0 = t[iu - 63] as usize;
        f0 = types >> 63;
        i -= 64;
    }

    while i >= 0 {
        let iu = i as usize;
        let c1 = c0;
        c0 = t[iu] as usize;
        let f1 = f0;
        f0 = u64::from(c0 + (f1 as usize) > c1);
        sa[m] = (iu + 1) as i32;
        m -= (f0 & !f1) as usize;
        i -= 1;
    }
    (n - 1) - m
}

/// Range variant of [`count_and_gather_lms_suffixes_8u_avx2`] for the multi-threaded driver.
///
/// Starts from position `hi` (symbol `t[hi]`, type `f_hi`: `1` = L) and steps `i` from `hi - 1`
/// down to `stop`, which finalizes positions `hi ..= stop + 1`: their (symbol, type pair) counts go
/// to `buckets[0..1024]` (cleared first) and their LMS positions are written downwards from
/// `sa[top]`. When `zero` is set (`stop == 0`) position `0` is counted too. No slot outside
/// `sa[floor ..= top]` is written. Returns the number of LMS positions found.
///
/// # Safety
/// `stop < hi < t.len()`; `sa[floor ..= top]` must be writable and not accessed concurrently;
/// the region must hold every LMS position found (`top + 1 - floor >= count`).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,popcnt,bmi1")]
pub(crate) unsafe fn count_and_gather_lms_suffixes_8u_range_avx2(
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
    assert!(stop < hi && hi < t.len() && buckets.len() >= 4 * ALPHABET_SIZE);
    buckets[..4 * ALPHABET_SIZE].fill(0);
    let mut hist = [[0i32; 4 * ALPHABET_SIZE]; 4];
    let mut index = [0u16; 64];

    let tptr = t.as_ptr();
    let mut m = top;
    let mut c0 = t[hi] as usize;
    let mut f0 = f_hi;
    let mut i = hi as isize - 1;

    let two = _mm256_set1_epi8(2);
    while i >= (stop + 63) as isize && m >= floor + LMS_MARGIN {
        let iu = i as usize;
        prefetch_r(tptr.wrapping_sub(256).wrapping_add(iu));
        // SAFETY: `iu >= 63` and `iu + 1 <= hi < t.len()`.
        let (types, r1, r0) = unsafe { classify64(tptr, iu, f0) };
        let f1 = types & 1;
        // SAFETY: `floor <= m <= top`.
        unsafe { *sa.add(m) = (iu + 1) as i32 };
        m -= (f1 & !f0) as usize;
        buckets[(c0 << 2) + (f0 + f0 + f1) as usize] += 1;

        let pred = types >> 1;
        let pair1 = _mm256_sub_epi8(_mm256_and_si256(expand_mask(types as u32), two), expand_mask(pred as u32));
        let pair0 = _mm256_sub_epi8(
            _mm256_and_si256(expand_mask((types >> 32) as u32), two),
            expand_mask((pred >> 32) as u32),
        );
        // SAFETY: `index` has 64 `u16` slots = 4 x 32 bytes.
        unsafe {
            let ip = index.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(ip, _mm256_unpacklo_epi8(r1, pair1));
            _mm256_storeu_si256(ip.add(1), _mm256_unpackhi_epi8(r1, pair1));
            _mm256_storeu_si256(ip.add(2), _mm256_unpacklo_epi8(r0, pair0));
            _mm256_storeu_si256(ip.add(3), _mm256_unpackhi_epi8(r0, pair0));
        }
        // SAFETY: every index is `symbol + 256 * pair` with `pair <= 3`, i.e. `< 1024`.
        unsafe {
            let h = hist.as_mut_ptr() as *mut i32;
            let ix = index.as_ptr();
            for q in (0..60).step_by(4) {
                *h.add(*ix.add(q) as usize) += 1;
                *h.add(1024 + *ix.add(q + 1) as usize) += 1;
                *h.add(2048 + *ix.add(q + 2) as usize) += 1;
                *h.add(3072 + *ix.add(q + 3) as usize) += 1;
            }
            *h.add(*ix.add(60) as usize) += 1;
            *h.add(1024 + *ix.add(61) as usize) += 1;
            *h.add(2048 + *ix.add(62) as usize) += 1;
        }
        // SAFETY: `m >= floor + LMS_MARGIN`: the 8-lane stores stay inside `sa[floor ..= top]`.
        m = unsafe { store_lms_suffixes(sa, m, iu, !types & pred) };

        c0 = t[iu - 63] as usize;
        f0 = types >> 63;
        i -= 64;
    }

    while i >= stop as isize {
        let iu = i as usize;
        let c1 = c0;
        c0 = t[iu] as usize;
        let f1 = f0;
        f0 = u64::from(c0 + (f1 as usize) > c1);
        if f0 & !f1 != 0 {
            // SAFETY: an LMS position; the caller guarantees room for all of them in the region.
            unsafe { *sa.add(m) = (iu + 1) as i32 };
            m = m.wrapping_sub(1);
        }
        buckets[(c1 << 2) + (f1 + f1 + f0) as usize] += 1;
        i -= 1;
    }
    if zero {
        buckets[(c0 << 2) + (f0 + f0) as usize] += 1;
    }

    for j in 0..4 * ALPHABET_SIZE {
        buckets[((j % ALPHABET_SIZE) << 2) + j / ALPHABET_SIZE] += hist[0][j] + hist[1][j] + hist[2][j] + hist[3][j];
    }
    top.wrapping_sub(m)
}

/// Range variant of [`gather_lms_suffixes_8u_avx2`] (same stepping contract as
/// [`count_and_gather_lms_suffixes_8u_range_avx2`], without counting).
///
/// # Safety
/// Same as [`count_and_gather_lms_suffixes_8u_range_avx2`].
#[target_feature(enable = "avx2,popcnt,bmi1")]
pub(crate) unsafe fn gather_lms_suffixes_8u_range_avx2(
    t: &[u8],
    sa: *mut i32,
    hi: usize,
    f_hi: u64,
    stop: usize,
    top: usize,
    floor: usize,
) -> usize {
    assert!(stop < hi && hi < t.len());
    let tptr = t.as_ptr();
    let mut m = top;
    let mut c0 = t[hi] as usize;
    let mut f0 = f_hi;
    let mut i = hi as isize - 1;

    while i >= (stop + 63) as isize && m >= floor + LMS_MARGIN {
        let iu = i as usize;
        prefetch_r(tptr.wrapping_sub(256).wrapping_add(iu));
        // SAFETY: `iu >= 63` and `iu + 1 <= hi < t.len()`.
        let (types, _, _) = unsafe { classify64(tptr, iu, f0) };
        let f1 = types & 1;
        // SAFETY: `floor <= m <= top`.
        unsafe { *sa.add(m) = (iu + 1) as i32 };
        m -= (f1 & !f0) as usize;
        // SAFETY: `m >= floor + LMS_MARGIN`: the 8-lane stores stay inside `sa[floor ..= top]`.
        m = unsafe { store_lms_suffixes(sa, m, iu, !types & (types >> 1)) };
        c0 = t[iu - 63] as usize;
        f0 = types >> 63;
        i -= 64;
    }

    while i >= stop as isize {
        let iu = i as usize;
        let c1 = c0;
        c0 = t[iu] as usize;
        let f1 = f0;
        f0 = u64::from(c0 + (f1 as usize) > c1);
        if f0 & !f1 != 0 {
            // SAFETY: an LMS position; the caller guarantees room for all of them in the region.
            unsafe { *sa.add(m) = (iu + 1) as i32 };
            m = m.wrapping_sub(1);
        }
        i -= 1;
    }
    top.wrapping_sub(m)
}
