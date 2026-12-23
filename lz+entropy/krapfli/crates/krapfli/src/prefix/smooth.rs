// SPDX-License-Identifier: MIT
//! Histogram smoothing that makes code lengths cheaper to run-length encode.
//!
//! Ported from `BrotliOptimizeHuffmanCountsForRle` in `c/enc/entropy_encode.c`
//! of Google Brotli v1.2.1 (MIT license). The smoothed histogram is only used
//! to derive candidate code lengths; costs are always measured against the
//! true histogram, and every symbol that occurs keeps a non-zero count.

use crate::checked;

/// Tolerance (24.8 fixed point) for joining a count into a stride.
const STREAK_LIMIT: i64 = 1240;

/// Returns a smoothed copy of `counts`, or `None` when smoothing does not apply.
#[must_use]
pub fn smooth_for_rle(counts: &[u32]) -> Option<Vec<u32>> {
    let nonzero = counts.iter().filter(|&&c| c != 0).count();
    if nonzero < 16 {
        return None;
    }
    let length = counts.iter().rposition(|&c| c != 0)?.saturating_add(1);
    let mut out: Vec<u32> = counts.to_vec();
    let body = out.get_mut(..length)?;
    let smallest = body.iter().copied().filter(|&c| c != 0).min()?;
    if smallest < 4 && length.saturating_sub(nonzero) < 6 {
        fill_isolated_zeros(body);
    }
    if nonzero < 28 {
        return Some(out);
    }
    let good = good_for_rle(body)?;
    collapse_strides(body, &good);
    Some(out)
}

/// Sets isolated zero counts between two non-zero counts to one.
fn fill_isolated_zeros(counts: &mut [u32]) {
    for i in 1..counts.len().saturating_sub(1) {
        let prev = counts.get(i.saturating_sub(1)).copied().unwrap_or(0);
        let next = counts.get(i.saturating_add(1)).copied().unwrap_or(0);
        if let Some(c) = counts.get_mut(i)
            && prev != 0
            && *c == 0
            && next != 0
        {
            *c = 1;
        }
    }
}

/// Marks runs that already code well: 5+ zeros or 7+ equal non-zero counts.
/// `None` if the allocation fails.
fn good_for_rle(counts: &[u32]) -> Option<Vec<bool>> {
    let mut good = checked::filled(counts.len(), false)?;
    let mut start = 0usize;
    while start < counts.len() {
        let value = counts.get(start).copied().unwrap_or(0);
        let run = counts
            .get(start..)
            .map_or(1, |r| r.iter().take_while(|&&c| c == value).count());
        let long = (value == 0 && run >= 5) || (value != 0 && run >= 7);
        if long && let Some(slots) = good.get_mut(start..start.saturating_add(run)) {
            slots.fill(true);
        }
        start = start.saturating_add(run.max(1));
    }
    Some(good)
}

/// Running state of the stride collapse.
struct Stride {
    len: usize,
    sum: u64,
    limit: i64,
}

fn initial_limit(counts: &[u32], i: usize) -> i64 {
    let n = counts.len();
    let at = |k: usize| i64::from(counts.get(k).copied().unwrap_or(0));
    if i.saturating_add(2) < n {
        let three = at(i)
            .saturating_add(at(i.saturating_add(1)))
            .saturating_add(at(i.saturating_add(2)));
        (three.saturating_mul(256) / 3).saturating_add(420)
    } else if i < n {
        at(i).saturating_mul(256)
    } else {
        0
    }
}

/// Replaces strides of similar counts by their average.
fn collapse_strides(counts: &mut [u32], good: &[bool]) {
    let n = counts.len();
    let mut s = Stride {
        len: 0,
        sum: 0,
        limit: initial_limit(counts, 0),
    };
    for i in 0..=n {
        let here = i64::from(counts.get(i).copied().unwrap_or(0));
        let diff = here.saturating_mul(256).saturating_sub(s.limit);
        let ends = i == n
            || good.get(i).copied().unwrap_or(false)
            || (i != 0 && good.get(i.saturating_sub(1)).copied().unwrap_or(false))
            || !(-STREAK_LIMIT..STREAK_LIMIT).contains(&diff);
        if ends {
            flush_stride(counts, i, &s);
            s.len = 0;
            s.sum = 0;
            s.limit = initial_limit(counts, i);
        }
        s.len = s.len.saturating_add(1);
        if i != n {
            s.sum = s
                .sum
                .saturating_add(u64::from(counts.get(i).copied().unwrap_or(0)));
            update_limit(&mut s);
        }
    }
}

fn update_limit(s: &mut Stride) {
    let len = u64::try_from(s.len).unwrap_or(u64::MAX).max(1);
    if s.len >= 4 {
        let avg = s
            .sum
            .saturating_mul(256)
            .saturating_add(len / 2)
            .checked_div(len)
            .unwrap_or(0);
        s.limit = i64::try_from(avg).unwrap_or(i64::MAX);
    }
    if s.len == 4 {
        s.limit = s.limit.saturating_add(120);
    }
}

/// Collapses the stride ending just before `end`, if it is long enough.
fn flush_stride(counts: &mut [u32], end: usize, s: &Stride) {
    if !(s.len >= 4 || (s.len >= 3 && s.sum == 0)) {
        return;
    }
    let len = u64::try_from(s.len).unwrap_or(u64::MAX).max(1);
    let mut value = s.sum.saturating_add(len / 2).checked_div(len).unwrap_or(0);
    if value == 0 {
        value = 1;
    }
    if s.sum == 0 {
        value = 0;
    }
    let value = u32::try_from(value).unwrap_or(u32::MAX);
    let start = end.saturating_sub(s.len);
    if let Some(run) = counts.get_mut(start..end) {
        run.fill(value);
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::excessive_nesting
)]
mod tests {
    use super::*;

    #[test]
    fn small_histograms_untouched() {
        assert_eq!(smooth_for_rle(&[1, 2, 3]), None);
        assert_eq!(smooth_for_rle(&[0; 10]), None);
    }

    fn random_count(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let r = (*seed >> 40) as u32;
        if r.is_multiple_of(3) {
            0
        } else {
            r % 50 + (r % 7) * 100
        }
    }

    #[test]
    fn keeps_occurring_symbols() {
        let mut seed = 7u64;
        for _ in 0..200 {
            let counts: Vec<u32> = (0..256).map(|_| random_count(&mut seed)).collect();
            let Some(s) = smooth_for_rle(&counts) else {
                continue;
            };
            assert_eq!(s.len(), counts.len());
            assert!(counts.iter().zip(&s).all(|(a, b)| *a == 0 || *b != 0));
        }
    }

    #[test]
    fn flattens_similar_counts() {
        let counts: Vec<u32> = (0..64).map(|i| 1000 + (i % 3)).collect();
        let s = smooth_for_rle(&counts).unwrap();
        assert!(s.windows(2).filter(|w| w[0] != w[1]).count() < 8);
        let mut gaps = vec![2u32; 20];
        gaps[10] = 0;
        let filled = smooth_for_rle(&gaps).unwrap();
        assert_ne!(filled[10], 0);
    }

    /// A direct transliteration of `BrotliOptimizeHuffmanCountsForRle` (Google Brotli
    /// v1.2.1, `c/enc/entropy_encode.c`), kept in C style as an independent oracle.
    #[allow(
        clippy::cognitive_complexity,
        clippy::too_many_lines,
        reason = "kept in the shape of the C source so the two can be compared line by line"
    )]
    fn reference(input: &[u32]) -> Option<Vec<u32>> {
        let mut counts = input.to_vec();
        let mut length = counts.len();
        let nonzero_count = counts.iter().filter(|&&c| c != 0).count();
        if nonzero_count < 16 {
            return None;
        }
        while length != 0 && counts[length - 1] == 0 {
            length -= 1;
        }
        if length == 0 {
            return None;
        }
        let nonzeros = counts[..length].iter().filter(|&&c| c != 0).count();
        let smallest = counts[..length]
            .iter()
            .copied()
            .filter(|&c| c != 0)
            .min()
            .unwrap();
        if smallest < 4 && length - nonzeros < 6 {
            for i in 1..length - 1 {
                if counts[i - 1] != 0 && counts[i] == 0 && counts[i + 1] != 0 {
                    counts[i] = 1;
                }
            }
        }
        if nonzeros < 28 {
            return Some(counts);
        }
        let mut good = vec![false; length];
        let mut symbol = counts[0];
        let mut step = 0usize;
        for i in 0..=length {
            if i == length || counts[i] != symbol {
                if (symbol == 0 && step >= 5) || (symbol != 0 && step >= 7) {
                    for k in 0..step {
                        good[i - k - 1] = true;
                    }
                }
                step = 1;
                if i != length {
                    symbol = counts[i];
                }
            } else {
                step += 1;
            }
        }
        let at = |c: &Vec<u32>, k: usize| u64::from(c.get(k).copied().unwrap_or(0));
        let mut stride = 0u64;
        let mut limit = 256 * (at(&counts, 0) + at(&counts, 1) + at(&counts, 2)) / 3 + 420;
        let mut sum = 0u64;
        for i in 0..=length {
            let ends = i == length
                || good[i]
                || (i != 0 && good[i - 1])
                || (256 * at(&counts, i))
                    .wrapping_sub(limit)
                    .wrapping_add(1240)
                    >= 2 * 1240;
            if ends {
                if stride >= 4 || (stride >= 3 && sum == 0) {
                    let mut count = (sum + stride / 2) / stride;
                    if count == 0 {
                        count = 1;
                    }
                    if sum == 0 {
                        count = 0;
                    }
                    for k in 0..stride as usize {
                        counts[i - k - 1] = count as u32;
                    }
                }
                stride = 0;
                sum = 0;
                if i + 2 < length {
                    limit =
                        256 * (at(&counts, i) + at(&counts, i + 1) + at(&counts, i + 2)) / 3 + 420;
                } else if i < length {
                    limit = 256 * at(&counts, i);
                } else {
                    limit = 0;
                }
            }
            stride += 1;
            if i != length {
                sum += at(&counts, i);
                if stride >= 4 {
                    limit = (256 * sum + stride / 2) / stride;
                }
                if stride == 4 {
                    limit += 120;
                }
            }
        }
        Some(counts)
    }

    /// Histograms made of runs: zeros, near-equal counts, and steps, so that every branch of the
    /// smoothing (isolated zeros, good runs, stride collapse and its limits) is reached.
    fn structured(seed: &mut u64, len: usize) -> Vec<u32> {
        let mut next = |m: u64| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*seed >> 33) % m
        };
        let mut out = Vec::new();
        while out.len() < len {
            let run = next(14) as usize + 1;
            let base = match next(5) {
                0 => 0,
                1 => next(4) as u32,
                2 => 1 + next(8) as u32,
                3 => 50 + next(50) as u32,
                _ => 1000 + next(3000) as u32,
            };
            let jitter = [0u64, 1, 3, 12][next(4) as usize];
            for _ in 0..run {
                let j = if jitter == 0 { 0 } else { next(jitter) as u32 };
                out.push(if base == 0 { 0 } else { base + j });
            }
        }
        out.truncate(len);
        out
    }

    #[test]
    fn matches_the_reference_implementation() {
        let mut seed = 0xC0FF_EE11u64;
        let mut changed = 0;
        let mut applied = 0;
        for round in 0..3000 {
            let len = [16usize, 24, 30, 40, 64, 100, 256][round % 7];
            let counts = structured(&mut seed, len);
            let want = reference(&counts);
            let got = smooth_for_rle(&counts);
            assert_eq!(got, want, "{counts:?}");
            applied += usize::from(got.is_some());
            changed += usize::from(got.as_deref().is_some_and(|g| g != counts.as_slice()));
        }
        assert!(applied > 500 && changed > 500, "{applied} {changed}");
    }

    #[test]
    fn pinned_examples() {
        // Fewer than 16 used symbols: untouched. All zero: untouched.
        assert_eq!(smooth_for_rle(&[5; 15]), None);
        // 16 used symbols with small counts and an isolated zero: the zero becomes one.
        let mut c = vec![2u32; 20];
        c[7] = 0;
        let mut want = vec![2u32; 20];
        want[7] = 1;
        assert_eq!(smooth_for_rle(&c), Some(want));
        // Two zeros in a row are not isolated.
        c[8] = 0;
        assert_eq!(smooth_for_rle(&c), Some(c.clone()));
        // 28 used symbols with counts within tolerance collapse to their average.
        let near: Vec<u32> = (0..32).map(|i| 1000 + i % 4).collect();
        assert_eq!(smooth_for_rle(&near), Some(vec![1002; 32]));
    }

    #[test]
    fn stride_average_rounds_like_the_reference() {
        // Counts near the edge of the stride tolerance: rounding the running average by half the
        // stride length (not its remainder) decides whether a count joins the stride.
        let cases: [&[u32]; 3] = [
            &[
                78, 78, 78, 78, 78, 6, 7, 6, 8, 8, 7, 7, 6, 8, 6, 6, 7, 7, 2, 13, 3, 11, 8, 5, 10,
                4, 2, 12, 5, 9, 11, 7, 2055, 2056, 2056, 2055, 2064, 2059, 2063, 2061,
            ],
            &[
                0, 0, 0, 64, 62, 66, 64, 63, 62, 60, 64, 65, 66, 66, 62, 66, 59, 64, 64, 64, 64,
                64, 64, 64, 64, 64, 64, 64, 64, 64, 8, 8, 8, 8, 8, 8,
            ],
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 7, 1, 1,
                1, 1, 8, 9, 9, 7, 7, 7, 9, 8, 8, 7, 5, 6, 12, 3, 6, 1, 5, 10, 11, 3208,
            ],
        ];
        for counts in cases {
            assert_eq!(smooth_for_rle(counts), reference(counts), "{counts:?}");
        }
    }
}
