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
//! 3. `ExecCode`: x86 `E8`/`E9` or ARM64 `BL` density (see [`crate::bcj::detect`]).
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
    /// Measured entropy of the window in thousandths of a bit per byte (8000 is random).
    pub entropy_millibits: u32,
    /// Detected fixed record length for binary tables, when there is a clear one.
    pub record_stride: Option<u16>,
}

/// Scans an input buffer and classifies its dominant structural kind.
pub fn scan_segment(input: &[u8]) -> ScanResult {
    scan_segment_windowed(input, DEFAULT_WINDOW)
}

/// Like [`scan_segment`] with an explicit window size (a window of zero is treated as one byte).
pub fn scan_segment_windowed(input: &[u8], window: usize) -> ScanResult {
    let window = window.max(1);
    let win = &input[..input.len().min(window)];
    let (kind, entropy_millibits, record_stride) = classify(win);
    ScanResult {
        kind,
        recommended_cut: recommended_cut(input, window),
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

fn histogram(data: &[u8]) -> [u64; 256] {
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

fn classify(win: &[u8]) -> (StreamKind, u32, Option<u16>) {
    let n = win.len();
    let hist = histogram(win);
    let entropy = entropy_millibits(&hist, n as u64);
    if n >= MIN_ENTROPY_INPUT && entropy > HIGH_ENTROPY_MILLIBITS && !has_hidden_structure(win) {
        return (StreamKind::HighEntropyRaw, entropy, None);
    }
    if n < 16 {
        return (StreamKind::Generic, entropy, None);
    }
    if let Some(kind) = magic_kind(win) {
        return (kind, entropy, None);
    }
    if bcj::detect(win).is_some() {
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
    let distinct = hist.iter().filter(|&&c| c > 0).count();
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

fn recommended_cut(input: &[u8], window: usize) -> usize {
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
    use crate::bcj::test_data::{fake_arm64, fake_x86};
    use crate::wrt::test_data::english;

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
}
