//! Fast stream scanner classifying input segments and semantic cut boundaries.
//!
//! The scanner makes one pass over a bounded window of the input (4 MiB by default). It builds
//! a byte histogram with four interleaved tables, measures entropy, and then runs a few cheap
//! structure tests on a sample. Byte searches use SWAR (eight bytes per step, no `unsafe`).
//!
//! Classification order, first match wins:
//! 1. `HighEntropyRaw`: more than 7.90 bits per byte on at least 4 KiB, unless a bounded
//!    structure check finds confirmed repeated 8-byte strings or a stride delta (1, 2, 4 or 8
//!    bytes) with a much lower entropy (ramps, wide counters, gradients, repeated random
//!    blocks), or a PDF partition whose syntax and unpacked streams make at least 1/64 of the
//!    window (see [`crate::repr::pdf_repr`]). Such windows go on to the tests below.
//! 2. File signatures: WAV, BMP, PNM, ELF, PE.
//! 3. `ExecCode`: x86 or ARM64 branches (see [`crate::bcj::sample`]).
//! 4. `Image2D` / `AudioPcm`: smooth 8-bit or smooth 16-bit little-endian signals.
//! 5. Text-like data splits into `Markup`, `StructuredTable` (delimited lines) or `Text`.
//! 6. Binary data with a sharp fixed record period is a `StructuredTable`, else `Generic`.
//!
//! For inputs longer than the window the scanner also proposes `recommended_cut`, a split point
//! at or before the window end that lands on a natural boundary: a TAR header, the end of a PDF
//! `endobj` line, the end of a `</page>` line, or a newline. Shorter inputs return their full
//! length.

use crate::bcj;
use crate::repr::pdf_repr;
use crate::repr::tar_repr::{tar_chksum_ok, tar_parse_size};
use uz_kernels::StreamKind;

/// Default size of the scanned window and the largest segment the cut search considers.
pub const DEFAULT_WINDOW: usize = 4 << 20;
/// Entropy above this many thousandths of a bit per byte marks data as incompressible.
pub const HIGH_ENTROPY_MILLIBITS: u32 = 7900;

const SAMPLE_BYTES: usize = 256 << 10;
const STRIDE_SAMPLE: usize = 64 << 10;
const MAX_STRIDE: usize = 64;
const MIN_ENTROPY_INPUT: usize = 4096;
/// Shorter inputs hold too few branches to tell code from data.
const MIN_CODE_INPUT: usize = 16 << 10;
/// Chunk size for incremental byte-histogram scanning in [`classify`].
const HIST_EARLY_EXIT_CHUNK: usize = 64 << 10;
/// Conservative safety margin (in millibits) below [`HIGH_ENTROPY_MILLIBITS`] required before
/// early-exiting the byte histogram via the continuous water-filling upper bound.
///
/// Soundness proof:
/// - Any completion `x` of the remaining `r = n - scanned` bytes satisfies `x_i >= c_i` and
///   `sum(x) = n`. Because `u -> u * log2(u)` is strictly convex on `[0, inf)`, exact Shannon
///   entropy `H_exact(x) = log2(n) - (1/n) * sum_i x_i log2(x_i)` is uniquely maximized over
///   real completions by water-filling `x*` up to a common level `L`.
/// - `uz_kernels::fixed_math::log2_f32_det(u as f32)` has absolute error `< 3e-6` bits across
///   `u in [1, 2^64)` (and `< 1e-6` bits for `L in [1/255, 1)`). Since the weights `x_i / n` are
///   non-negative and sum to `1`, both `entropy_millibits` and the water-filling evaluation differ
///   from exact Shannon entropy by at most `2 * 3e-6 = 6e-6` bits (`0.006` millibits) each, for a
///   combined worst-case discrepancy `< 0.012` millibits.
/// - Requiring `wf_millibits <= HIGH_ENTROPY_MILLIBITS - 2.0` (`7898.0`, versus the `7900.5`
///   rounding threshold for `> 7900`) leaves a `2.5` millibit margin (> 200x worst-case error),
///   making a false early exit mathematically impossible.
const WATERFILL_MARGIN_MILLIBITS: f64 = 2.0;
/// Minimum total excess mass above `floor(n / 256)` (as `n / WATERFILL_MIN_EXCESS_DIV`) required
/// before evaluating the water-filling upper bound.
///
/// In the water-filling solution `x*`, the water level satisfies `L <= n / 256`, so the excess
/// above `n / 256` equals `E = sum_i max(0, c_i - n / 256)`. By convexity of `8 - H(p)` over the
/// simplex with total variation distance `e = E / n < 1 / 40 = 0.025`, `max(8 - H(p)) < 0.082`
/// bits (`H(p) > 7.918 > 7.900`). Using `floor(n / 256)` only overestimates `E`, so skipping
/// water-filling when `excess < n / 40` is strictly conservative and eliminates sorting and
/// `log2` work on high-entropy windows.
const WATERFILL_MIN_EXCESS_DIV: u64 = 40;
const CUT_SEARCH_BACK: usize = 64 << 10;
/// Head bytes searched for an `endobj` keyword when the input has no `%PDF-` header.
const PDF_SIGNAL_BYTES: usize = 256 << 10;
const MAX_TABLE_LINES: usize = 4096;

// Structure veto, run only on windows that already look incompressible. Its work is bounded by
// these constants whatever the window size.
/// 8-byte strings indexed at a fixed step across the window.
const VETO_ANCHORS: usize = 4096;
/// Positions probed against the index, split into evenly spaced runs of one anchor step.
const VETO_PROBE_BUDGET: usize = 64 << 10;
const VETO_TABLE_BITS: u32 = 13;
/// Disjoint chunks, evenly spread, whose stride deltas are measured.
const VETO_DELTA_CHUNKS: usize = 4;
const VETO_DELTA_CHUNK: usize = 8 << 10;
const VETO_DELTA_STRIDES: [usize; 4] = [1, 2, 4, 8];
/// A stride delta below this entropy (one bit under random, far outside sampling noise even at
/// 4 KiB) vetoes the raw bypass.
const VETO_DELTA_MILLIBITS: u32 = 7000;
/// A PDF window is coded when its compressible bytes make at least 1/64 of it.
const VETO_PDF_SHARE: usize = 64;

/// Result of scanning an input window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanResult {
    pub kind: StreamKind,
    /// Byte offset where the caller should split a long input. Equals the input length when
    /// the input fits in the window.
    pub recommended_cut: usize,
    pub is_high_entropy: bool,
    /// Measured entropy of the window (or of the scanned prefix when early-exiting a window
    /// proven not to exceed [`HIGH_ENTROPY_MILLIBITS`]) in thousandths of a bit per byte
    /// (8000 is random).
    pub entropy_millibits: u32,
    /// Detected fixed record length for binary tables, when there is a clear one.
    pub record_stride: Option<u16>,
}

/// Scans an input buffer and classifies its dominant structural kind.
pub fn scan_segment(input: &[u8]) -> ScanResult {
    scan_segment_windowed(input, DEFAULT_WINDOW)
}

/// Like [`scan_segment`] with an explicit window size (a window of zero is treated as one byte).
///
/// Its two halves can run apart: [`segment_cut`] finds where the next window starts, so cuts are
/// searched in turn, while [`classify_window`], by far the slower, can run on many windows at once.
pub fn scan_segment_windowed(input: &[u8], window: usize) -> ScanResult {
    let win = &input[..input.len().min(window.max(1))];
    classify_window(win, segment_cut(input, window))
}

/// Classifies `win`, the window in which [`segment_cut`] found `cut`.
///
/// `win` is the whole window, also past the cut. The segment alone may look like another kind
/// (one short line before random bytes), and its archive would hold other bytes.
pub fn classify_window(win: &[u8], cut: usize) -> ScanResult {
    let (kind, entropy_millibits, record_stride) = classify(win);
    ScanResult {
        kind,
        recommended_cut: cut,
        is_high_entropy: kind == StreamKind::HighEntropyRaw,
        entropy_millibits,
        record_stride,
    }
}

// ---------------------------------------------------------------------------------------------
// SWAR helpers
// ---------------------------------------------------------------------------------------------

const LO: u64 = 0x0101_0101_0101_0101;
const HI: u64 = 0x8080_8080_8080_8080;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;

#[inline]
fn rd64(s: &[u8], i: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&s[i..i + 8]);
    u64::from_le_bytes(a)
}

/// True when any byte of `x` is zero (exact as a yes/no answer).
#[inline]
fn has_zero_byte(x: u64) -> bool {
    (x.wrapping_sub(LO) & !x & HI) != 0
}

/// Exact number of zero bytes in `x`.
#[inline]
fn zero_byte_count(x: u64) -> u32 {
    let t = (x & LOW7).wrapping_add(LOW7);
    (!(t | x | LOW7)).count_ones()
}

/// Index of the last occurrence of `needle`, scanning eight bytes at a time from the end.
pub(crate) fn rfind_byte(hay: &[u8], needle: u8) -> Option<usize> {
    let pat = LO * needle as u64;
    let mut end = hay.len();
    while end >= 8 {
        if has_zero_byte(rd64(hay, end - 8) ^ pat) {
            for j in (end - 8..end).rev() {
                if hay[j] == needle {
                    return Some(j);
                }
            }
        }
        end -= 8;
    }
    hay[..end].iter().rposition(|&b| b == needle)
}

/// Index of the last occurrence of `needle` in `hay`.
pub(crate) fn rfind_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    let mut end = hay.len() - needle.len() + 1;
    while end > 0 {
        let p = rfind_byte(&hay[..end], needle[0])?;
        if &hay[p..p + needle.len()] == needle {
            return Some(p);
        }
        end = p;
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------

/// How often each byte value is in `data`.
pub fn byte_histogram(data: &[u8]) -> [u64; 256] {
    let mut t = [[0u32; 256]; 4];
    let mut total = [0u64; 256];
    // Flush the 32-bit tables before they could overflow.
    for block in data.chunks(1 << 30) {
        for table in &mut t {
            table.fill(0);
        }
        let (quads, rest) = block.as_chunks::<4>();
        for c in quads {
            t[0][c[0] as usize] += 1;
            t[1][c[1] as usize] += 1;
            t[2][c[2] as usize] += 1;
            t[3][c[3] as usize] += 1;
        }
        for &b in rest {
            t[0][b as usize] += 1;
        }
        for (i, slot) in total.iter_mut().enumerate() {
            *slot += u64::from(t[0][i]) + u64::from(t[1][i]) + u64::from(t[2][i]) + u64::from(t[3][i]);
        }
    }
    total
}

/// Jensen-Shannon divergence of two byte distributions: how many bits more a byte takes, on average,
/// when one order-0 model codes as much of both as when each has its own. From 0 for the same
/// distribution to 1 for no value in common, whatever the lengths. 0 if there are no bytes in one.
pub fn histogram_divergence(a: &[u64; 256], b: &[u64; 256]) -> f32 {
    let [total_a, total_b] = [a, b].map(|hist| hist.iter().sum::<u64>() as f32);
    if total_a == 0.0 || total_b == 0.0 {
        return 0.0;
    }
    let mut bits = 0.0;
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (a as f32 / total_a, b as f32 / total_b);
        for share in [a, b] {
            if share > 0.0 {
                bits += share * uz_kernels::fixed_math::log2_f32_det(2.0 * share / (a + b));
            }
        }
    }
    bits / 2.0
}

fn entropy_millibits(hist: &[u64; 256], total: u64) -> u32 {
    if total == 0 {
        return 0;
    }
    let n = total as f64;
    let mut s = 0.0f64;
    for &c in hist {
        if c > 0 {
            let c = c as f64;
            s += c * f64::from(uz_kernels::fixed_math::log2_f32_det(c as f32));
        }
    }
    let bits = (f64::from(uz_kernels::fixed_math::log2_f32_det(n as f32)) - s / n).max(0.0);
    (bits * 1000.0).round() as u32
}

/// Upper bound (in millibits) on the Shannon entropy of any completion of `hist` (summing to
/// `scanned`) with `r = total - scanned` remaining bytes, via continuous water-filling.
///
/// Uses [`uz_kernels::fixed_math::log2_f32_det`] for cross-platform determinism without `libm`.
fn waterfill_upper_bound_millibits(hist: &[u64; 256], scanned: u64, total: u64) -> f64 {
    debug_assert!(scanned < total);
    let r = total - scanned;
    let mut a = *hist;
    a.sort_unstable();

    let mut prefix_sum = a[0];
    let mut k = 1usize;
    while k < 256 {
        // Bucket `k` is submerged iff filling `0..k` up to `a[k]` uses at most `r` bytes:
        // `k * a[k] - prefix_sum <= r`  <=>  `r + prefix_sum >= k * a[k]`.
        if u128::from(r) + u128::from(prefix_sum) < u128::from(k as u64) * u128::from(a[k]) {
            break;
        }
        prefix_sum += a[k];
        k += 1;
    }
    if k == 256 {
        // All 256 symbols can be raised to uniform `total / 256`, achieving 8.000 bits.
        return 8000.0;
    }

    let submerged_sum = (r + prefix_sum) as f64;
    let level = submerged_sum / (k as f64);
    let mut s = submerged_sum * f64::from(uz_kernels::fixed_math::log2_f32_det(level as f32));
    for &c in &a[k..] {
        // Since `r > 0` and the loop only breaks when `k * a[k] > r + prefix_sum > 0`,
        // every remaining count `c >= a[k] > 0`.
        let cf = c as f64;
        s += cf * f64::from(uz_kernels::fixed_math::log2_f32_det(cf as f32));
    }
    let n = total as f64;
    let bits = (f64::from(uz_kernels::fixed_math::log2_f32_det(n as f32)) - s / n).max(0.0);
    bits * 1000.0
}

/// Scans `win` for its byte histogram, stopping early once `distinct >= 8` and the water-filling
/// upper bound proves that no completion of the remaining bytes can exceed
/// [`HIGH_ENTROPY_MILLIBITS`].
///
/// Returns `(entropy_millibits, distinct, is_full_scan)`:
/// - `is_full_scan == true`: `entropy_millibits` and `distinct` are exact over all of `win`.
/// - `is_full_scan == false`: early exit; full-window entropy is proven `<= HIGH_ENTROPY_MILLIBITS`,
///   `distinct >= 8` holds for the full window, and `entropy_millibits` is the prefix entropy.
fn scan_histogram(win: &[u8]) -> (u32, usize, bool) {
    let n = win.len();
    if n < MIN_ENTROPY_INPUT || n <= HIST_EARLY_EXIT_CHUNK {
        let hist = byte_histogram(win);
        let entropy = entropy_millibits(&hist, n as u64);
        let distinct = hist.iter().filter(|&&c| c > 0).count();
        return (entropy, distinct, true);
    }

    let n_u64 = n as u64;
    let uniform_floor = n_u64 / 256;
    let min_excess = n_u64 / WATERFILL_MIN_EXCESS_DIV;
    let threshold = f64::from(HIGH_ENTROPY_MILLIBITS) - WATERFILL_MARGIN_MILLIBITS;

    let mut total = [0u64; 256];
    let mut t = [[0u32; 256]; 4];
    let mut scanned = 0usize;
    let mut since_flush = 0usize;

    for chunk in win.chunks(HIST_EARLY_EXIT_CHUNK) {
        // Flush 32-bit tables before they could overflow (only relevant for > 1 GiB windows).
        if since_flush + chunk.len() > (1 << 30) {
            for (i, slot) in total.iter_mut().enumerate() {
                *slot += u64::from(t[0][i])
                    + u64::from(t[1][i])
                    + u64::from(t[2][i])
                    + u64::from(t[3][i]);
            }
            for table in &mut t {
                table.fill(0);
            }
            since_flush = 0;
        }

        let (quads, rest) = chunk.as_chunks::<4>();
        for c in quads {
            t[0][c[0] as usize] += 1;
            t[1][c[1] as usize] += 1;
            t[2][c[2] as usize] += 1;
            t[3][c[3] as usize] += 1;
        }
        for &b in rest {
            t[0][b as usize] += 1;
        }
        scanned += chunk.len();
        since_flush += chunk.len();

        let remaining = n - scanned;
        if remaining < MIN_ENTROPY_INPUT || (scanned as u64) < min_excess {
            continue;
        }

        let mut distinct = 0usize;
        let mut excess = 0u64;
        for i in 0..256 {
            let c = total[i]
                + u64::from(t[0][i])
                + u64::from(t[1][i])
                + u64::from(t[2][i])
                + u64::from(t[3][i]);
            distinct += usize::from(c > 0);
            excess += c.saturating_sub(uniform_floor);
        }
        if distinct >= 8 && excess >= min_excess {
            let mut cur = [0u64; 256];
            for (i, slot) in cur.iter_mut().enumerate() {
                *slot = total[i]
                    + u64::from(t[0][i])
                    + u64::from(t[1][i])
                    + u64::from(t[2][i])
                    + u64::from(t[3][i]);
            }
            if waterfill_upper_bound_millibits(&cur, scanned as u64, n_u64) <= threshold {
                let prefix_entropy = entropy_millibits(&cur, scanned as u64);
                return (prefix_entropy, distinct, false);
            }
        }
    }

    let mut distinct = 0usize;
    for (i, slot) in total.iter_mut().enumerate() {
        let c = *slot
            + u64::from(t[0][i])
            + u64::from(t[1][i])
            + u64::from(t[2][i])
            + u64::from(t[3][i]);
        *slot = c;
        distinct += usize::from(c > 0);
    }
    let entropy = entropy_millibits(&total, n_u64);
    (entropy, distinct, true)
}

/// Up to `max` bytes taken from the middle of `data`.
fn middle_sample(data: &[u8], max: usize) -> &[u8] {
    if data.len() <= max {
        data
    } else {
        let start = ((data.len() - max) / 2) & !7;
        &data[start..start + max]
    }
}

/// Smooth 8-bit signal: neighbouring bytes differ far less than bytes differ from the mean.
fn is_smooth_bytes(s: &[u8]) -> bool {
    if s.len() < 1024 {
        return false;
    }
    let n = s.len() as u64;
    let sum: u64 = s.iter().map(|&b| u64::from(b)).sum();
    let mean = (sum / n) as i64;
    let dev: u64 = s.iter().map(|&b| (i64::from(b) - mean).unsigned_abs()).sum();
    let sad: u64 = s
        .windows(2)
        .map(|w| (i16::from(w[0]) - i16::from(w[1])).unsigned_abs() as u64)
        .sum();
    dev >= 8 * n && sad * 3 < dev
}

/// Smooth signed 16-bit little-endian signal (slowly changing PCM audio).
fn is_smooth_pcm16(s: &[u8]) -> bool {
    let m = s.len() / 2;
    if m < 512 {
        return false;
    }
    let v: Vec<i64> = s
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i64::from(i16::from_le_bytes(c)))
        .collect();
    let mean = v.iter().sum::<i64>() / m as i64;
    let dev: u64 = v.iter().map(|&x| (x - mean).unsigned_abs()).sum();
    let sad: u64 = v.windows(2).map(|w| (w[0] - w[1]).unsigned_abs()).sum();
    dev >= 256 * m as u64 && sad * 4 < dev
}

struct TextStats {
    control: u64,
    lt: u64,
    gt: u64,
    closers: u64,
}

fn text_stats(s: &[u8]) -> TextStats {
    let mut st = TextStats { control: 0, lt: 0, gt: 0, closers: 0 };
    let mut prev = 0u8;
    for &b in s {
        if (b < 32 && b != b'\t' && b != b'\n' && b != b'\r') || b == 127 {
            st.control += 1;
        }
        match b {
            b'<' => st.lt += 1,
            b'>' => {
                st.gt += 1;
                if prev == b'/' {
                    st.closers += 1;
                }
            }
            b'/' if prev == b'<' => st.closers += 1,
            _ => {}
        }
        prev = b;
    }
    st
}

fn is_markup(st: &TextStats, n: usize) -> bool {
    st.lt >= 8 && st.gt >= 8 && st.lt * 512 >= n as u64 && st.closers * 3 >= st.lt
}

/// True when most lines carry the same non-zero number of one delimiter (CSV, TSV, pipes).
fn is_delimited_table(s: &[u8]) -> bool {
    const DELIMS: [u8; 4] = *b",\t|;";
    let mut lines: Vec<[u16; 4]> = Vec::new();
    let mut cur = [0u16; 4];
    for &b in s {
        if b == b'\n' {
            lines.push(cur);
            cur = [0; 4];
            if lines.len() >= MAX_TABLE_LINES {
                break;
            }
        } else {
            for (slot, &d) in cur.iter_mut().zip(DELIMS.iter()) {
                if b == d {
                    *slot = slot.saturating_add(1);
                }
            }
        }
    }
    if lines.len() < 8 {
        return false;
    }
    for j in 0..DELIMS.len() {
        let mut v: Vec<u16> = lines.iter().map(|l| l[j]).collect();
        v.sort_unstable();
        let (mut best_val, mut best_run) = (0u16, 0usize);
        let mut i = 0;
        while i < v.len() {
            let mut k = i;
            while k < v.len() && v[k] == v[i] {
                k += 1;
            }
            if k - i > best_run {
                best_run = k - i;
                best_val = v[i];
            }
            i = k;
        }
        if best_val >= 1 && best_run * 100 >= lines.len() * 85 {
            return true;
        }
    }
    false
}

/// Fraction of positions where `s[i] == s[i + k]`, compared eight bytes at a time.
fn equal_fraction(s: &[u8], k: usize) -> f32 {
    let n = s.len() - k;
    let mut eq = 0u64;
    let mut i = 0;
    while i + 8 <= n {
        eq += u64::from(zero_byte_count(rd64(s, i) ^ rd64(s, i + k)));
        i += 8;
    }
    while i < n {
        eq += u64::from(s[i] == s[i + k]);
        i += 1;
    }
    eq as f32 / n as f32
}

/// Finds a clear fixed record length (2 to 64 bytes) in binary data.
///
/// A real record period shows up as a sharp peak: bytes repeat at exactly that distance far more
/// often than at the neighbouring distances. Flat data (all zeros, constant fill) has no peak.
pub fn detect_record_stride(data: &[u8]) -> Option<u16> {
    let s = &data[..data.len().min(STRIDE_SAMPLE)];
    if s.len() < 1024 {
        return None;
    }
    let mut frac = [0f32; MAX_STRIDE + 2];
    for (k, slot) in frac.iter_mut().enumerate().skip(1) {
        *slot = equal_fraction(s, k);
    }
    let mut best = 0usize;
    let mut best_v = 0f32;
    for (k, &v) in frac.iter().enumerate().take(MAX_STRIDE + 1).skip(2) {
        if v > best_v + 1e-6 {
            best = k;
            best_v = v;
        }
    }
    if best == 0 || best_v < 0.40 || best_v < frac[best - 1] + 0.15 || best_v < frac[best + 1] + 0.15 {
        return None;
    }
    let period = (2..best)
        .find(|&d| best.is_multiple_of(d) && frac[d] >= best_v - 0.05)
        .unwrap_or(best);
    Some(period as u16)
}

/// Structure that order-0 entropy misses: called only on windows of at least
/// `MIN_ENTROPY_INPUT` bytes above `HIGH_ENTROPY_MILLIBITS`.
fn has_hidden_structure(win: &[u8]) -> bool {
    low_delta_residual(win) || has_confirmed_repeats(win) || pdf_worth_coding(win) || crate::repr::mp3_repr::looks_like_mp3(win)
}

/// PDF data whose compressible part (syntax, unfiltered streams) is at least
/// 1/`VETO_PDF_SHARE` of the window. Packed and image payloads alone push the order-0 entropy
/// over the bypass threshold; below this share the raw store loses less than it saves in time.
fn pdf_worth_coding(win: &[u8]) -> bool {
    let part = pdf_repr::partition(win);
    part.is_pdf() && part.compressible() * VETO_PDF_SHARE >= win.len()
}

/// True when the byte difference at some stride in `VETO_DELTA_STRIDES` has an entropy below
/// `VETO_DELTA_MILLIBITS` (ramps, modular counters, wrapped gradients and smooth signals).
fn low_delta_residual(win: &[u8]) -> bool {
    let n = win.len();
    let chunk = VETO_DELTA_CHUNK.min(n / VETO_DELTA_CHUNKS);
    let mut hists = [[0u64; 256]; VETO_DELTA_STRIDES.len()];
    for k in 0..VETO_DELTA_CHUNKS {
        let start = k * (n - chunk) / (VETO_DELTA_CHUNKS - 1);
        let c = &win[start..start + chunk];
        for (h, &s) in hists.iter_mut().zip(VETO_DELTA_STRIDES.iter()) {
            for (&a, &b) in c[s..].iter().zip(c) {
                h[usize::from(a.wrapping_sub(b))] += 1;
            }
        }
    }
    hists.iter().zip(VETO_DELTA_STRIDES).any(|(h, s)| {
        let total = (VETO_DELTA_CHUNKS * (chunk - s)) as u64;
        entropy_millibits(h, total) < VETO_DELTA_MILLIBITS
    })
}

/// True when 8-byte strings repeat at a distance of 8 or more in at least an eighth of the
/// probe runs, each repeat confirmed byte for byte.
///
/// Anchors are taken every `step` bytes; each probe run is `step` bytes long, so any probe run
/// that lies inside a copy of earlier (or later) data meets exactly one anchor of the other copy.
/// Probe runs are spread evenly, so the check finds data that repeats over most of the window.
fn has_confirmed_repeats(win: &[u8]) -> bool {
    let n = win.len();
    let positions = n - 7;
    let step = (n / VETO_ANCHORS).max(8);
    let slot = |x: u64| (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - VETO_TABLE_BITS)) as usize;
    let mut table = vec![usize::MAX; 1 << VETO_TABLE_BITS];
    for a in (0..positions).step_by(step) {
        table[slot(rd64(win, a))] = a;
    }
    let runs = (VETO_PROBE_BUDGET / step).min(n / step).max(1);
    let spacing = n / runs;
    let mut hits = 0usize;
    for r in 0..runs {
        let start = r * spacing;
        for q in start..(start + step).min(positions) {
            let x = rd64(win, q);
            let p = table[slot(x)];
            if p != usize::MAX && p.abs_diff(q) >= 8 && rd64(win, p) == x {
                hits += 1;
                break;
            }
        }
    }
    hits >= 2 && hits * 8 >= runs
}

fn magic_kind(d: &[u8]) -> Option<StreamKind> {
    if d.len() >= 12 && d.starts_with(b"RIFF") && &d[8..12] == b"WAVE" {
        return Some(StreamKind::AudioPcm);
    }
    if d.len() >= 54 && d.starts_with(b"BM") && d[6..10] == [0, 0, 0, 0] {
        let dib = u32::from_le_bytes([d[14], d[15], d[16], d[17]]);
        if matches!(dib, 12 | 40 | 52 | 56 | 108 | 124) {
            return Some(StreamKind::Image2D);
        }
    }
    if d.len() >= 3 && d[0] == b'P' && (d[1] == b'5' || d[1] == b'6') && matches!(d[2], b'\n' | b' ' | b'\t' | b'\r') {
        return Some(StreamKind::Image2D);
    }
    if d.starts_with(&[0x7F, b'E', b'L', b'F']) {
        return Some(StreamKind::ExecCode);
    }
    if d.len() >= 64 && d.starts_with(b"MZ") {
        let off = u32::from_le_bytes([d[0x3C], d[0x3D], d[0x3E], d[0x3F]]) as usize;
        if off.checked_add(4).is_some_and(|e| e <= d.len()) && &d[off..off + 4] == b"PE\0\0" {
            return Some(StreamKind::ExecCode);
        }
    }
    None
}

/// True for executable code, also where no branch filter helps: the record and image transforms
/// of the other kinds break its matches.
fn is_code(win: &[u8]) -> bool {
    win.len() >= MIN_CODE_INPUT && bcj::sample(win).is_code()
}

fn classify(win: &[u8]) -> (StreamKind, u32, Option<u16>) {
    let n = win.len();
    let (entropy, distinct, is_full_scan) = scan_histogram(win);
    if is_full_scan
        && n >= MIN_ENTROPY_INPUT
        && entropy > HIGH_ENTROPY_MILLIBITS
        && !has_hidden_structure(win)
    {
        return (StreamKind::HighEntropyRaw, entropy, None);
    }
    if n < 16 {
        return (StreamKind::Generic, entropy, None);
    }
    if let Some(kind) = magic_kind(win) {
        return (kind, entropy, None);
    }
    if is_code(win) {
        return (StreamKind::ExecCode, entropy, None);
    }
    let mid = middle_sample(win, SAMPLE_BYTES);
    if is_smooth_bytes(mid) {
        return (StreamKind::Image2D, entropy, None);
    }
    if is_smooth_pcm16(mid) {
        return (StreamKind::AudioPcm, entropy, None);
    }
    let head = &win[..n.min(SAMPLE_BYTES)];
    let st = text_stats(head);
    if st.control * 100 <= head.len() as u64 && distinct >= 8 {
        let kind = if is_markup(&st, head.len()) {
            StreamKind::Markup
        } else if is_delimited_table(head) {
            StreamKind::StructuredTable
        } else {
            StreamKind::Text
        };
        return (kind, entropy, None);
    }
    match detect_record_stride(win) {
        Some(k) => (StreamKind::StructuredTable, entropy, Some(k)),
        None => (StreamKind::Generic, entropy, None),
    }
}

// ---------------------------------------------------------------------------------------------
// Cut search
// ---------------------------------------------------------------------------------------------

/// Offsets of the TAR entry headers that start at or before `end` (at most `max_count`).
/// Returns `None` when the input does not begin with a valid TAR header.
pub(crate) fn tar_header_offsets(input: &[u8], end: usize, max_count: usize) -> Option<Vec<usize>> {
    if input.len() < 512 || !tar_chksum_ok(&input[..512]) {
        return None;
    }
    let mut offsets = Vec::new();
    let mut off = 0usize;
    while offsets.len() < max_count
        && off <= end
        && off.checked_add(512).is_some_and(|e| e <= input.len())
        && tar_chksum_ok(&input[off..off + 512])
    {
        offsets.push(off);
        let Some(size) = tar_parse_size(&input[off..off + 512]) else { break };
        let advance = 512u64.saturating_add(size.saturating_add(511) & !511);
        let Some(next) = (off as u64).checked_add(advance).and_then(|v| usize::try_from(v).ok()) else {
            break;
        };
        off = next;
    }
    Some(offsets)
}

/// Offset of the last TAR header that starts at or before `end`, when the input is a TAR.
fn tar_header_cut(input: &[u8], end: usize) -> Option<usize> {
    let last = *tar_header_offsets(input, end, usize::MAX)?.last()?;
    (last > 0).then_some(last)
}

/// End of the line holding the last `endobj` keyword in the last quarter of the window (at least
/// `CUT_SEARCH_BACK` bytes), when the input is PDF data: a `%PDF-` header, or an `endobj` in its
/// first `PDF_SIGNAL_BYTES`. A segment cut there holds whole objects, so `pdf_repr` sees every
/// stream payload of the segment complete instead of leaving a cut stream in the syntax lane.
fn pdf_endobj_cut(input: &[u8], window: usize) -> Option<usize> {
    let head = &input[..input.len().min(PDF_SIGNAL_BYTES)];
    if !pdf_repr::has_pdf_header(input) && rfind_subslice(head, b"endobj").is_none() {
        return None;
    }
    let lo = window.saturating_sub((window / 4).max(CUT_SEARCH_BACK));
    let mut end = window;
    while let Some(p) = rfind_subslice(&input[lo..end], b"endobj") {
        let at = lo + p;
        end = at;
        if at > 0 && !matches!(input[at - 1], b' ' | b'\n' | b'\r' | b'\t' | b'\x0c' | b'\0') {
            continue;
        }
        let cut = match (input.get(at + 6), input.get(at + 7)) {
            (Some(b'\r'), Some(b'\n')) => at + 8,
            (Some(b'\r' | b'\n'), _) => at + 7,
            _ => continue,
        };
        if cut <= window {
            return Some(cut);
        }
    }
    None
}

/// Where to split `input` when it is longer than `window` (zero is treated as one byte): the
/// `recommended_cut` of [`scan_segment_windowed`], without the classification.
pub fn segment_cut(input: &[u8], window: usize) -> usize {
    let window = window.max(1);
    let len = input.len();
    if len <= window {
        return len;
    }
    if let Some(cut) = tar_header_cut(input, window) {
        return cut;
    }
    if let Some(cut) = pdf_endobj_cut(input, window) {
        return cut;
    }
    let lo = window.saturating_sub(CUT_SEARCH_BACK);
    let region = &input[lo..window];
    if let Some(p) = rfind_subslice(region, b"</page>") {
        let mut cut = lo + p + 7;
        if input.get(cut) == Some(&b'\n') {
            cut += 1;
        }
        return cut;
    }
    if let Some(p) = rfind_byte(region, b'\n') {
        return lo + p + 1;
    }
    window
}

#[cfg(test)]
pub(crate) mod test_data {
    use crate::wrt::test_data::english;

    pub(crate) fn lcg(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed >> 8
    }

    pub(crate) fn random_bytes(len: usize, mut seed: u32) -> Vec<u8> {
        (0..len).map(|_| (lcg(&mut seed) >> 3) as u8).collect()
    }

    pub(crate) fn xml_pages(pages: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..pages {
            out.extend_from_slice(format!("  <page>\n    <title>Article {i}</title>\n    <text>").as_bytes());
            out.extend_from_slice(&english(300 + i % 50));
            out.extend_from_slice(b"</text>\n  </page>\n");
        }
        out
    }

    pub(crate) fn csv(rows: usize) -> Vec<u8> {
        let mut out = b"id,name,score,city\n".to_vec();
        for i in 0..rows {
            out.extend_from_slice(format!("{i},user{},{},town{}\n", i * 7 % 101, i * 13 % 997, i % 17).as_bytes());
        }
        out
    }

    pub(crate) fn binary_records(count: usize) -> Vec<u8> {
        let mut seed = 99u32;
        let mut out = Vec::new();
        for id in 0..count as u32 {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&((id % 3) as u16).to_le_bytes());
            out.extend_from_slice(&[0, 0]);
            out.extend_from_slice(b"REC1");
            out.extend_from_slice(&u64::from((id * 37) % 5000).to_le_bytes());
            out.extend_from_slice(&lcg(&mut seed).to_le_bytes());
        }
        out
    }

    fn tar_entry(out: &mut Vec<u8>, name: &str, body: &[u8]) {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..108].copy_from_slice(b"0000644\0");
        h[124..136].copy_from_slice(format!("{:011o}\0", body.len()).as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].copy_from_slice(b"        ");
        h[156] = b'0';
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        let sum: u32 = h.iter().map(|&b| u32::from(b)).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(body);
        out.resize(out.len().div_ceil(512) * 512, 0);
    }

    pub(crate) fn tar_bytes(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, body) in entries {
            tar_entry(&mut out, name, body);
        }
        out.extend_from_slice(&[0u8; 1024]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_data::*;
    use super::*;
    use crate::bcj::test_data::{fake_arm64, fake_glyphs, fake_x86, unlinked_x86};
    use crate::wrt::test_data::english;

    #[test]
    fn histogram_divergence_goes_from_same_to_disjoint() {
        let of = |bytes: &[u8]| byte_histogram(bytes);
        let abc = of(b"abc");
        assert_eq!(histogram_divergence(&abc, &abc), 0.0);
        assert!(histogram_divergence(&abc, &of(&b"abc".repeat(1000))).abs() < 1e-5, "lengths matter");
        assert!((histogram_divergence(&abc, &of(b"xy")) - 1.0).abs() < 1e-5);
        // One model gives `a` 3/4 and `b` 1/4: 0.8113 bit a byte, against 0 for the first and 1 for
        // the second.
        let half = histogram_divergence(&of(b"aa"), &of(b"ab"));
        assert!((half - 0.3113).abs() < 1e-4, "{half}");
        assert_eq!(half, histogram_divergence(&of(b"ab"), &of(b"aa")));
        assert_eq!(histogram_divergence(&abc, &of(b"")), 0.0);
    }

    #[test]
    fn high_entropy_random_data() {
        let r = scan_segment(&random_bytes(65_536, 1));
        assert_eq!(r.kind, StreamKind::HighEntropyRaw);
        assert!(r.is_high_entropy);
        assert!(r.entropy_millibits > HIGH_ENTROPY_MILLIBITS);
        assert_eq!(r.recommended_cut, 65_536);
    }

    #[test]
    fn plain_text_and_small_inputs_are_not_high_entropy() {
        let r = scan_segment(&english(20_000));
        assert_eq!(r.kind, StreamKind::Text);
        assert!(!r.is_high_entropy);
        assert!(r.entropy_millibits < 5000);
        assert_eq!(scan_segment(&[]).kind, StreamKind::Generic);
        assert_eq!(scan_segment(&[]).recommended_cut, 0);
        assert_eq!(scan_segment(b"tiny").kind, StreamKind::Generic);
        // Too little evidence to call 1 KiB of random bytes incompressible.
        assert_ne!(scan_segment(&random_bytes(1024, 5)).kind, StreamKind::HighEntropyRaw);
    }

    #[test]
    fn xml_markup() {
        assert_eq!(scan_segment(&xml_pages(60)).kind, StreamKind::Markup);
    }

    #[test]
    fn delimited_text_table() {
        assert_eq!(scan_segment(&csv(800)).kind, StreamKind::StructuredTable);
    }

    #[test]
    fn binary_fixed_records() {
        let r = scan_segment(&binary_records(1500));
        assert_eq!(r.kind, StreamKind::StructuredTable);
        assert_eq!(r.record_stride, Some(24));
    }

    #[test]
    fn x86_and_arm64_streams_are_exec_code() {
        assert_eq!(scan_segment(&fake_x86(65_536)).kind, StreamKind::ExecCode);
        assert_eq!(scan_segment(&fake_arm64(65_536)).kind, StreamKind::ExecCode);
        assert_eq!(scan_segment(&unlinked_x86(65_536)).kind, StreamKind::ExecCode);
        assert!(!is_code(&fake_x86(MIN_CODE_INPUT - 1)));
        assert!(!is_code(&fake_glyphs(65_536)));
        let mut elf = vec![0x7F, b'E', b'L', b'F'];
        elf.extend(std::iter::repeat_n(0u8, 100));
        assert_eq!(scan_segment(&elf).kind, StreamKind::ExecCode);
    }

    #[test]
    fn smooth_image_and_audio() {
        let mut seed = 3u32;
        let img: Vec<u8> = (0..256usize)
            .flat_map(|y| (0..256usize).map(move |x| ((x + y) / 2) as u8))
            .map(|b| b.wrapping_add((lcg(&mut seed) % 3) as u8))
            .collect();
        assert_eq!(scan_segment(&img).kind, StreamKind::Image2D);

        let pcm: Vec<u8> = (0..16_384usize)
            .flat_map(|i| {
                let v = (12_000.0 * (i as f64 * 0.07).sin()) as i16;
                v.to_le_bytes()
            })
            .collect();
        assert_eq!(scan_segment(&pcm).kind, StreamKind::AudioPcm);

        let mut wav = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
        wav.extend_from_slice(&[16, 0, 0, 0, 1, 0, 2, 0]);
        assert_eq!(scan_segment(&wav).kind, StreamKind::AudioPcm);
    }

    #[test]
    fn flat_data_is_generic() {
        assert_eq!(scan_segment(&vec![0u8; 50_000]).kind, StreamKind::Generic);
        assert_eq!(scan_segment(&vec![0xA5u8; 50_000]).kind, StreamKind::Generic);
    }

    #[test]
    fn cut_lands_on_newline_in_long_text() {
        let text = english(20_000)
            .chunks(37)
            .flat_map(|c| c.iter().copied().chain(std::iter::once(b'\n')))
            .collect::<Vec<u8>>();
        let r = scan_segment_windowed(&text, 10_000);
        assert!(r.recommended_cut <= 10_000 && r.recommended_cut > 9_900);
        assert_eq!(text[r.recommended_cut - 1], b'\n');
    }

    #[test]
    fn cut_lands_after_page_end() {
        let xml = xml_pages(200);
        let window = xml.len() / 2;
        let r = scan_segment_windowed(&xml, window);
        assert!(r.recommended_cut <= window);
        assert!(xml[..r.recommended_cut].ends_with(b"</page>\n"));
    }

    #[test]
    fn cut_lands_on_tar_header() {
        let entries: Vec<(String, Vec<u8>)> = (0..40)
            .map(|i| (format!("dir/file{i}.txt"), english(3000 + i * 10)))
            .collect();
        let refs: Vec<(&str, Vec<u8>)> = entries.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = tar_bytes(&refs);
        let window = tar.len() / 2;
        let r = scan_segment_windowed(&tar, window);
        assert!(r.recommended_cut > 0 && r.recommended_cut <= window);
        assert_eq!(r.recommended_cut % 512, 0);
        assert!(tar_chksum_ok(&tar[r.recommended_cut..r.recommended_cut + 512]));
    }

    #[test]
    fn short_input_cut_is_full_length_and_no_delimiter_falls_back_to_window() {
        let data = english(1000);
        assert_eq!(scan_segment(&data).recommended_cut, data.len());
        let blob = vec![b'x'; 5000];
        assert_eq!(scan_segment_windowed(&blob, 2000).recommended_cut, 2000);
    }

    /// A window is classified whole, past its cut too: a short segment cut from noise counts as
    /// noise, although its own bytes do not show it.
    #[test]
    fn a_window_is_classified_whole_wherever_its_cut_is() {
        let window = 64 << 10;
        // Random bytes whose only line end is the eleventh byte.
        let mut input = random_bytes(window + 1, 21);
        for b in input.iter_mut().filter(|b| **b == b'\n') {
            *b = 0;
        }
        input[10] = b'\n';
        let cut = segment_cut(&input, window);
        assert_eq!(cut, 11);
        let scan = classify_window(&input[..window], cut);
        assert_eq!(scan, scan_segment_windowed(&input, window));
        assert_eq!((scan.kind, scan.recommended_cut), (StreamKind::HighEntropyRaw, 11));
        assert_eq!(classify_window(&input[..cut], cut).kind, StreamKind::Generic);
    }

    #[test]
    fn a_scan_is_its_cut_and_its_classification() {
        let tar = tar_bytes(&[("a.txt", english(3000)), ("b.txt", english(5000))]);
        let inputs = [
            Vec::new(),
            b"tiny".to_vec(),
            english(20_000),
            xml_pages(60),
            csv(800),
            binary_records(1500),
            fake_x86(65_536),
            tar,
            packed_pdf(8, 4096, true),
            random_bytes(65_536, 1),
        ];
        for (i, input) in inputs.iter().enumerate() {
            for window in [0, 1, 4096, input.len() / 2, input.len(), input.len() + 1] {
                let scan = scan_segment_windowed(input, window);
                let cut = segment_cut(input, window);
                let win = &input[..input.len().min(window.max(1))];
                assert_eq!(scan.recommended_cut, cut, "input {i}, window {window}");
                assert_eq!(scan, classify_window(win, cut), "input {i}, window {window}");
            }
        }
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn splitmix_bytes(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len.div_ceil(8)).flat_map(|_| splitmix64(&mut seed).to_le_bytes()).take(len).collect()
    }

    fn xoshiro_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut sm = seed;
        let mut s = [0u64; 4];
        for v in &mut s {
            *v = splitmix64(&mut sm);
        }
        let mut out = Vec::with_capacity(len + 8);
        while out.len() < len {
            let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
            let t = s[1] << 17;
            s[2] ^= s[0];
            s[3] ^= s[1];
            s[1] ^= s[2];
            s[0] ^= s[3];
            s[2] ^= t;
            s[3] = s[3].rotate_left(45);
            out.extend_from_slice(&r.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    /// 64-bit LCG (Knuth MMIX constants), top byte of each state.
    fn lcg64_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (x >> 56) as u8
            })
            .collect()
    }

    /// Adaptive order-1 binary arithmetic coding of `text`: a stand-in for already compressed data.
    fn arith_compressed(text: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut probs = vec![32_768u32; 256 * 256];
        {
            let mut enc = uz_kernels::coder::Encoder::new(&mut out);
            let mut prev = 0usize;
            for &b in text {
                let mut node = 1usize;
                for i in (0..8).rev() {
                    let bit = u32::from(b >> i) & 1;
                    let p = &mut probs[prev * 256 + node];
                    enc.encode(bit as i32, (*p).clamp(64, 65_472));
                    if bit == 1 {
                        *p += (65_536 - *p) >> 4;
                    } else {
                        *p -= *p >> 4;
                    }
                    node = node * 2 + bit as usize;
                }
                prev = usize::from(b);
            }
            enc.flush();
        }
        out
    }

    fn assert_vetoed(name: &str, data: &[u8]) {
        let r = scan_segment(data);
        assert!(r.entropy_millibits > HIGH_ENTROPY_MILLIBITS, "{name}: entropy {} too low for the test", r.entropy_millibits);
        assert_ne!(r.kind, StreamKind::HighEntropyRaw, "{name}: structure not detected");
        assert!(!r.is_high_entropy, "{name}");
    }

    #[test]
    fn structured_high_entropy_data_is_not_stored_raw() {
        let ramp: Vec<u8> = (0..65_536usize).map(|i| i as u8).collect();
        assert_vetoed("byte ramp", &ramp);
        assert_vetoed("byte ramp 4096", &ramp[..4096]);

        // Modular counters with a large odd step: every byte lane is close to uniform.
        let c16: Vec<u8> = (0..32_768u16).flat_map(|i| i.wrapping_mul(40_503).wrapping_add(7).to_le_bytes()).collect();
        assert_vetoed("16-bit counter", &c16);
        let c32: Vec<u8> = (0..65_536u32).flat_map(|i| i.wrapping_mul(0x9E37_79B9).to_le_bytes()).collect();
        assert_vetoed("32-bit counter", &c32);
        let c32be: Vec<u8> = (0..65_536u32).flat_map(|i| i.wrapping_mul(0x9E37_79B9).to_be_bytes()).collect();
        assert_vetoed("32-bit big-endian counter", &c32be);
        let c64: Vec<u8> = (0..32_768u64)
            .flat_map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(12_345).to_le_bytes())
            .collect();
        assert_vetoed("64-bit counter", &c64);

        let gradient: Vec<u8> = (0..400usize)
            .flat_map(|y| (0..300usize).map(move |x| (3 * x + 5 * y) as u8))
            .collect();
        assert_vetoed("wrapped 2D gradient", &gradient);

        for (block, copies) in [(16usize << 10, 8usize), (64 << 10, 4), (5000, 30)] {
            let b = splitmix_bytes(block, block as u64);
            let data: Vec<u8> = b.iter().copied().cycle().take(block * copies).collect();
            assert_vetoed(&format!("repeated {block} B random block"), &data);
            // Caught by the repeat check alone: deltas of random blocks look random.
            assert!(has_confirmed_repeats(&data) && !low_delta_residual(&data), "{block}");
        }
        assert!(low_delta_residual(&ramp) && low_delta_residual(&c64) && low_delta_residual(&gradient));
        assert!(!has_confirmed_repeats(&c64));
        // Repeats over half the window: random first half, copy of it as second half.
        let half = xoshiro_bytes(128 << 10, 77);
        let doubled = [half.clone(), half].concat();
        assert_vetoed("random data followed by its copy", &doubled);

        // A structured body behind an ELF header now reaches the signature test.
        let mut elf = vec![0x7F, b'E', b'L', b'F'];
        elf.extend_from_slice(&ramp);
        assert_eq!(scan_segment(&elf).kind, StreamKind::ExecCode);

        // Loud 16-bit PCM wrapping through the full range: never stored raw.
        let pcm: Vec<u8> = (0..65_536usize)
            .flat_map(|i| ((40_000.0 * (i as f64 * 0.013).sin()) as i32 as i16).to_le_bytes())
            .collect();
        assert_ne!(scan_segment(&pcm).kind, StreamKind::HighEntropyRaw);
    }

    #[test]
    fn random_and_compressed_data_stay_raw() {
        const SIZES: [usize; 6] = [4096, 6000, 16 << 10, 64 << 10, 100_000, 256 << 10];
        let mut cases = 0;
        for seed in 0..36u64 {
            let len = SIZES[seed as usize % SIZES.len()];
            let gens: [(&str, Vec<u8>); 3] = [
                ("splitmix64", splitmix_bytes(len, seed)),
                ("xoshiro256**", xoshiro_bytes(len, seed ^ 0xA5A5)),
                ("lcg64", lcg64_bytes(len, seed.wrapping_mul(0x1234_5678_9ABC))),
            ];
            for (name, data) in gens {
                let r = scan_segment(&data);
                assert_eq!(r.kind, StreamKind::HighEntropyRaw, "{name} seed {seed} len {len}");
                assert!(r.is_high_entropy);
                cases += 1;
            }
        }
        assert!(cases >= 100);
        assert_eq!(scan_segment(&random_bytes(256 << 10, 9)).kind, StreamKind::HighEntropyRaw);

        let packed = arith_compressed(&english(400_000));
        assert!(packed.len() >= 64 << 10, "compressed sample too short: {}", packed.len());
        for len in [4096usize, 16 << 10, 64 << 10, packed.len()] {
            assert_eq!(scan_segment(&packed[..len]).kind, StreamKind::HighEntropyRaw, "compressed len {len}");
        }
        // Random data behind an ELF header still goes to the raw bypass, as before.
        let mut elf = vec![0x7F, b'E', b'L', b'F'];
        elf.extend_from_slice(&splitmix_bytes(64 << 10, 3));
        assert_eq!(scan_segment(&elf).kind, StreamKind::HighEntropyRaw);
    }

    #[test]
    fn structure_veto_edge_sizes_and_determinism() {
        // Below 4096 bytes nothing is high entropy, ramp or not.
        let ramp: Vec<u8> = (0..4095usize).map(|i| i as u8).collect();
        assert_ne!(scan_segment(&ramp).kind, StreamKind::HighEntropyRaw);
        assert_ne!(scan_segment(&splitmix_bytes(4095, 1)).kind, StreamKind::HighEntropyRaw);
        assert_eq!(scan_segment(&splitmix_bytes(4096, 1)).kind, StreamKind::HighEntropyRaw);
        for data in [splitmix_bytes(70_000, 5), (0..70_000usize).map(|i| (i * 7) as u8).collect()] {
            let a = scan_segment(&data);
            assert_eq!(a, scan_segment(&data));
            assert_eq!(a, scan_segment(&data.clone()));
        }
        // The window bounds the check: a long random input stays raw at a small window.
        let big = xoshiro_bytes(1 << 20, 11);
        assert_eq!(scan_segment_windowed(&big, 300_000).kind, StreamKind::HighEntropyRaw);
    }

    /// `%PDF-` file with `objects` FlateDecode-labelled random payloads of `payload` bytes and an
    /// xref table.
    fn packed_pdf(objects: usize, payload: usize, header: bool) -> Vec<u8> {
        let mut p = if header { b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n".to_vec() } else { Vec::new() };
        for k in 0..objects {
            p.extend_from_slice(format!("{} 0 obj\n<< /Length {payload} /Filter /FlateDecode >>\nstream\n", k + 1).as_bytes());
            p.extend_from_slice(&xoshiro_bytes(payload, k as u64 + 1));
            p.extend_from_slice(b"\nendstream\nendobj\n");
        }
        p.extend_from_slice(format!("xref\n0 {}\n", objects + 1).as_bytes());
        for k in 0..=objects {
            p.extend_from_slice(format!("{:010} 00000 n \n", k * (payload + 60)).as_bytes());
        }
        p.extend_from_slice(b"trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n123\n%%EOF\n");
        p
    }

    #[test]
    fn cut_lands_after_pdf_endobj() {
        // 64 objects of 40 KiB: 2.6 MB, cut with a 1 MiB window.
        let pdf = packed_pdf(64, 40 << 10, true);
        let window = 1 << 20;
        for (name, input) in [("file", &pdf[..]), ("fragment", &pdf[pdf.len() / 3..])] {
            let cut = scan_segment_windowed(input, window).recommended_cut;
            assert!(cut <= window && cut > window - (window / 4), "{name}: cut {cut}");
            assert!(input[..cut].ends_with(b"\nendobj\n"), "{name}");
            let next_line = input[cut..].split(|&b| b == b'\n').next().unwrap();
            assert!(next_line.ends_with(b" 0 obj"), "{name}: next segment starts with an object");
        }
        // The cut keeps every stream of the first segment whole.
        let cut = scan_segment_windowed(&pdf, window).recommended_cut;
        let mut enc = Vec::new();
        assert!(pdf_repr::encode_with(&pdf[..cut], &mut enc, 0));
        let part = pdf_repr::partition(&pdf[..cut]);
        assert_eq!(part.lane_bytes[usize::from(pdf_repr::LANE_PACKED)], part.streams * (40 << 10));
        // No `endobj` in the search range (one payload larger than it): newline fallback.
        let big = packed_pdf(1, 3 << 20, true);
        let cut = scan_segment_windowed(&big, window).recommended_cut;
        assert!(cut <= window);
        assert!(!big[..cut].ends_with(b"endobj\n"));
        // Text that never mentions PDF keeps the newline cut.
        let text = b"plain line of text\n".repeat(80_000);
        let cut = scan_segment_windowed(&text, window).recommended_cut;
        assert!(cut <= window && cut > window - CUT_SEARCH_BACK && text[cut - 1] == b'\n');
    }

    #[test]
    fn pdf_with_compressible_syntax_is_not_stored_raw() {
        // 256 objects of 4 KiB: syntax is about 2.4 % of the file, above the 1/64 share.
        let pdf = packed_pdf(256, 4096, true);
        assert_vetoed("packed pdf", &pdf);
        // A later segment of the same file (no header) is still recognised.
        assert_vetoed("packed pdf fragment", &pdf[pdf.len() / 3..]);
        // One large payload: the syntax is far below 1/64, the raw store stays.
        let jpeg = packed_pdf(1, 1 << 20, true);
        assert_eq!(scan_segment(&jpeg).kind, StreamKind::HighEntropyRaw);
        // Random data with a stray header and no streams stays raw.
        let mut fake = b"%PDF-1.4\n".to_vec();
        fake.extend_from_slice(&xoshiro_bytes(1 << 20, 3));
        assert_eq!(scan_segment(&fake).kind, StreamKind::HighEntropyRaw);
    }

    #[test]
    fn swar_helpers_match_naive_search() {
        let mut seed = 17u32;
        for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 500] {
            let hay: Vec<u8> = (0..len).map(|_| (lcg(&mut seed) % 5) as u8).collect();
            for needle in 0u8..6 {
                assert_eq!(rfind_byte(&hay, needle), hay.iter().rposition(|&b| b == needle));
            }
            let pat = [1u8, 2];
            let naive = hay.windows(2).rposition(|w| w == pat);
            assert_eq!(rfind_subslice(&hay, &pat), naive);
            let x = rd64(&[0, 1, 0, 2, 0, 0, 3, 4, 9], 0);
            assert_eq!(zero_byte_count(x), 4);
        }
    }

    fn classify_reference(win: &[u8]) -> (StreamKind, bool, Option<u16>) {
        let n = win.len();
        let hist = byte_histogram(win);
        let entropy = entropy_millibits(&hist, n as u64);
        if n >= MIN_ENTROPY_INPUT && entropy > HIGH_ENTROPY_MILLIBITS && !has_hidden_structure(win) {
            return (StreamKind::HighEntropyRaw, true, None);
        }
        if n < 16 {
            return (StreamKind::Generic, false, None);
        }
        if let Some(kind) = magic_kind(win) {
            return (kind, false, None);
        }
        if is_code(win) {
            return (StreamKind::ExecCode, false, None);
        }
        let mid = middle_sample(win, SAMPLE_BYTES);
        if is_smooth_bytes(mid) {
            return (StreamKind::Image2D, false, None);
        }
        if is_smooth_pcm16(mid) {
            return (StreamKind::AudioPcm, false, None);
        }
        let head = &win[..n.min(SAMPLE_BYTES)];
        let st = text_stats(head);
        let distinct = hist.iter().filter(|&&c| c > 0).count();
        if st.control * 100 <= head.len() as u64 && distinct >= 8 {
            let kind = if is_markup(&st, head.len()) {
                StreamKind::Markup
            } else if is_delimited_table(head) {
                StreamKind::StructuredTable
            } else {
                StreamKind::Text
            };
            return (kind, false, None);
        }
        match detect_record_stride(win) {
            Some(k) => (StreamKind::StructuredTable, false, Some(k)),
            None => (StreamKind::Generic, false, None),
        }
    }

    fn assert_matches_reference(label: &str, win: &[u8]) {
        let got = classify_window(win, win.len());
        let expected = classify_reference(win);
        assert_eq!(
            (got.kind, got.is_high_entropy, got.record_stride),
            expected,
            "{label}: len={}",
            win.len()
        );
    }

    #[test]
    fn waterfill_bound_and_log2_det_error_margin() {
        let mut max_err = 0.0f64;
        for exp in 0..64u32 {
            let base = 1u64 << exp;
            for k in 0..128u64 {
                let u = base.saturating_add((base / 128).saturating_mul(k));
                let got = f64::from(uz_kernels::fixed_math::log2_f32_det(u as f32));
                let exact = (u as f64).log2();
                max_err = max_err.max((got - exact).abs());
            }
        }
        for num in 1..256u32 {
            let v = f64::from(num) / 255.0;
            let got = f64::from(uz_kernels::fixed_math::log2_f32_det(v as f32));
            let exact = v.log2();
            max_err = max_err.max((got - exact).abs());
        }
        assert!(max_err < 3e-6, "log2_f32_det max abs err {max_err} exceeded 3e-6");

        // Water-filling upper bound must upper-bound integer optimal completion.
        let win = english(256 << 10);
        let n = win.len() as u64;
        for &prefix_len in &[16 << 10, 64 << 10, 128 << 10, 192 << 10] {
            let hist = byte_histogram(&win[..prefix_len]);
            let ub = waterfill_upper_bound_millibits(&hist, prefix_len as u64, n);
            // Construct the exact integer water-filling completion (greedily increment min bucket).
            let mut completed = hist;
            let mut rem = n - prefix_len as u64;
            while rem > 0 {
                let min_v = *completed.iter().min().unwrap();
                let next_v = completed.iter().copied().filter(|&c| c > min_v).min().unwrap_or(u64::MAX);
                let count_min = completed.iter().filter(|&&c| c == min_v).count() as u64;
                let step = (next_v - min_v).min(rem / count_min);
                if step > 0 {
                    for c in &mut completed {
                        if *c == min_v {
                            *c += step;
                        }
                    }
                    rem -= step * count_min;
                } else {
                    for c in &mut completed {
                        if *c == min_v && rem > 0 {
                            *c += 1;
                            rem -= 1;
                        }
                    }
                }
            }
            let max_int_ent = entropy_millibits(&completed, n);
            assert!(
                ub + 0.5 >= f64::from(max_int_ent),
                "prefix {prefix_len}: ub={ub} < max_int_ent={max_int_ent}"
            );
        }
    }

    #[test]
    fn early_exit_triggers_on_compressible_and_never_on_random() {
        let text = english(DEFAULT_WINDOW);
        let (ent, distinct, is_full) = scan_histogram(&text);
        assert!(!is_full, "expected early exit on 4 MiB English text");
        assert!(distinct >= 8);
        assert!(ent <= HIGH_ENTROPY_MILLIBITS);
        assert_matches_reference("4 MiB english", &text);

        let rand = xoshiro_bytes(DEFAULT_WINDOW, 42);
        let (ent_r, distinct_r, is_full_r) = scan_histogram(&rand);
        assert!(is_full_r, "must not early-exit on 4 MiB random data");
        assert_eq!(distinct_r, 256);
        assert!(ent_r > HIGH_ENTROPY_MILLIBITS);
        assert_matches_reference("4 MiB random", &rand);
    }

    #[test]
    fn early_exit_matches_full_histogram_adversarial_and_boundaries() {
        // 1. Boundary sizes: 0..=4096 (dense around every threshold) and larger chunk boundaries.
        let big_rand = xoshiro_bytes(256 << 10, 9001);
        let big_text = english(256 << 10);
        for len in (0..=64)
            .chain(1020..=1030)
            .chain(4090..=4105)
            .chain((0..=4096).step_by(193))
            .chain([65_535, 65_536, 65_537, 69_631, 69_632, 131_072, 262_144])
        {
            assert_matches_reference("boundary rand", &big_rand[..len]);
            assert_matches_reference("boundary text", &big_text[..len]);
        }

        // 2. Seven distinct ASCII bytes in prefix + 8th distinct byte at the very last byte `n - 1`.
        //    Non-periodic so `detect_record_stride` returns `None`, distinguishing `Generic` (< 8)
        //    from `Text` (>= 8).
        for &len in &[65_536usize, 262_144, 1 << 20, DEFAULT_WINDOW] {
            let mut seed = 0x5EED_u32 ^ (len as u32);
            let mut seven: Vec<u8> = (0..len).map(|_| b'a' + (lcg(&mut seed) % 7) as u8).collect();
            assert_matches_reference("7 distinct only", &seven);
            assert_eq!(classify_window(&seven, len).kind, StreamKind::Generic);

            seven[len - 1] = b'h';
            assert_matches_reference("7 distinct + 8th at n-1", &seven);
            assert_eq!(classify_window(&seven, len).kind, StreamKind::Text);
        }

        // 3. Adversarial near-threshold windows: low-entropy / all-zero prefix + random tail
        //    sweeping right across 7895..=7905 millibits.
        for &(win_len, kind_label, fill_text) in &[
            (262_144usize, "256K zero+rand", false),
            (262_144usize, "256K text+rand", true),
            (DEFAULT_WINDOW, "4M zero+rand", false),
            (DEFAULT_WINDOW, "4M text+rand", true),
        ] {
            let tail = xoshiro_bytes(win_len, 12345 ^ win_len as u64);
            let pref_src = if fill_text { english(win_len) } else { vec![0u8; win_len] };

            // Binary-search prefix length where full-window entropy lands near 7900 millibits.
            let mut lo = 0usize;
            let mut hi = win_len / 2;
            let mut buf = tail.clone();
            while hi - lo > 16 {
                let mid = (lo + hi) / 2;
                buf[..mid].copy_from_slice(&pref_src[..mid]);
                buf[mid..].copy_from_slice(&tail[mid..]);
                let e = entropy_millibits(&byte_histogram(&buf), win_len as u64);
                if e > HIGH_ENTROPY_MILLIBITS {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }

            // Sweep around the exact crossover so we bracket 7895..=7905 millibits.
            let step = (win_len / 8192).max(1);
            let mut min_seen = u32::MAX;
            let mut max_seen = 0u32;
            for delta in -40isize..=40 {
                let p = (lo as isize + delta * step as isize).clamp(0, win_len as isize) as usize;
                buf[..p].copy_from_slice(&pref_src[..p]);
                buf[p..].copy_from_slice(&tail[p..]);
                let e = entropy_millibits(&byte_histogram(&buf), win_len as u64);
                min_seen = min_seen.min(e);
                max_seen = max_seen.max(e);
                assert_matches_reference(kind_label, &buf);
            }
            assert!(
                min_seen <= 7895 && max_seen >= 7905,
                "{kind_label}: sweep [{min_seen}..={max_seen}] did not bracket 7895..=7905"
            );
        }
    }
}
