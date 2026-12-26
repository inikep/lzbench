//! Zero-spin K-segment parallel scheduler for streaming `UZv2` compression and decompression.
//!
//! Parallelism uses `std::thread::scope` with `Mutex` + `Condvar` only (zero busy-wait loops).
//! Segment boundaries and per-worker memory plans are independent of thread count, and outputs
//! are assembled in strict segment order so `1T` and `NT` produce bit-identical archives.

use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Read, Write};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use uz_kernels::crc32::{crc32, crc32_combine};
use uz_kernels::{Error, MemoryPlan, Result, SpareThreads, StreamDescriptor, StreamKind, Tier};
use uz_transforms::dag::{PwPending, Staged, apply_owned_mt_level, apply_owned_staged};
use uz_transforms::SharedPwDict;
use uz_transforms::scanner::{ScanResult, scan_segment_windowed};

use crate::format::{
    ARCHIVE_FLAG_HAS_INDEX, ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_HEADER_LEN, DICT_KIND_PRED_WRT,
    MAX_SHARED_DICT_BYTES, RECORD_SHARED_DICT, SEG_FLAG_SHARED_WRT_DICT, SHARED_DICT_FLAG_RAW,
    SHARED_DICT_HEADER_LEN, SharedDictHeader, read_shared_dict_header, shared_dict_record_bytes,
    ArchiveHeader, ArchiveInfo, ArchiveOptions,
    CONTAINER_VERSION, DEFAULT_SEGMENT_BYTES, END_TRAILER_LEN, EndTrailer, FooterIndex, MAX_SEGMENT_BYTES,
    MIN_MAX_MEM_BYTES, RECORD_END, RECORD_SEGMENT, SEG_FLAG_BYPASS_STORE, SegmentHeader,
    SegmentSummary, encode_footer_index, footer_index_encoded_len, read_archive_header,
    read_end_trailer, read_exact_checked, read_footer_index_stream, read_segment_header,
    try_alloc_vec, write_archive_header, write_end_trailer, write_segment_record,
};

/// Clamps a requested worker thread count to the machine's available parallelism (and `1` when
/// the `multi-thread` feature is disabled).
pub fn clamp_workers(requested: usize) -> usize {
    if !cfg!(feature = "multi-thread") {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    if requested == 0 {
        avail
    } else {
        requested.min(avail).max(1)
    }
}

/// Computes the deterministic per-worker memory budget for a segment, independent of thread count.
///
/// Keeping this budget independent of `threads` ensures `1T` and `NT` compute the exact same
/// [`MemoryPlan`] and produce bit-identical archives.
pub fn worker_budget_for_tier(
    tier: Tier,
    level: i32,
    max_mem_bytes: usize,
    segment_bytes: usize,
) -> usize {
    let target = match tier {
        // What the encoder holds for this level and segment size, so that as many workers
        // run as the ceiling allows.
        #[cfg(feature = "cl")]
        Tier::Turbo => uz_models::cl::turbo_worker_budget(level, segment_bytes, max_mem_bytes),
        #[cfg(not(feature = "cl"))]
        Tier::Turbo => (64 << 20).max(segment_bytes.saturating_mul(4)),
        Tier::Balanced => {
            let base = if level >= 8 { 64 << 20 } else { 32 << 20 };
            base.max(segment_bytes.saturating_mul(18))
        }
        Tier::High => {
            let base = match level {
                ..=2 => 64 << 20,
                3..=4 => 128 << 20,
                5..=6 => 256 << 20,
                _ => 512 << 20,
            };
            base.max(segment_bytes.saturating_mul(6))
        }
        Tier::UltraCm => (256 << 20).max(segment_bytes.saturating_mul(6)),
        Tier::Extreme => (512 << 20).max(segment_bytes.saturating_mul(6)),
        Tier::Hutter1T => max_mem_bytes,
    };
    let clamped = target
        .min(max_mem_bytes)
        .max(MIN_MAX_MEM_BYTES.min(max_mem_bytes));
    if matches!(tier, Tier::High) && level >= 7 && clamped > 0 {
        let slots = (max_mem_bytes / clamped).max(1);
        max_mem_bytes / slots
    } else {
        clamped
    }
}

// ---------------------------------------------------------------------------------------------
// High (`cc`) worker count from the complete memory bound
// ---------------------------------------------------------------------------------------------
//
// `worker_budget_for_tier` chooses the plan each High segment is coded under (capped by
// `high_plan_budget` so one worker fits beside the reader buffer), and the codec admits the
// highest profile whose exact heap bound fits that plan (`uz_models::cc::encode_fits`). How
// many workers run is decided here, from what one worker really holds for the profiles that
// plan can select (`uz_models::cc` counts every table and buffer of the codec), plus the
// segments waiting in the pipeline and the reader buffer.

/// Peak heap of the High forward transform beside its input, per raw byte. shortcut: measured,
/// not derived: at most 7.29x on the 13 reference corpora in 4 MiB segments (samba, TAR), so
/// 16x leaves twice that; derive per transform if a new one may exceed it.
#[cfg(feature = "cc")]
const HIGH_FWD_TRANSFORM_FACTOR: usize = 16;
/// Same for the inverse transform (at most 3.00x measured).
#[cfg(feature = "cc")]
const HIGH_INV_TRANSFORM_FACTOR: usize = 8;
/// Fixed transform tables (dictionaries, histograms) beside the per-byte part.
#[cfg(feature = "cc")]
const HIGH_TRANSFORM_FIXED: usize = 1 << 20;
/// Per worker beside its segment: the thread stack (2 MiB by default), scanner and descriptor
/// allocations, and allocator rounding.
#[cfg(any(feature = "cc", feature = "cb"))]
const HIGH_WORKER_FIXED: usize = 4 << 20;
/// Coordinator state beside the workers: segment summaries, headers, I/O wrappers.
#[cfg(any(feature = "cc", feature = "cb"))]
const HIGH_MAIN_FIXED: usize = 1 << 20;
/// Room a High payload takes beyond its transformed bytes (the 10-byte codec header).
#[cfg(any(feature = "cc", feature = "cb"))]
const HIGH_PAYLOAD_SLACK: usize = 64;

/// Longest transformed segment a worker is sized for: a transform adds a header or a few
/// escapes (at most 15 bytes on the reference corpora). A longer one runs alone.
#[cfg(any(feature = "cc", feature = "cb"))]
const fn high_transformed_cap(seg_window: usize) -> usize {
    seg_window.saturating_add(seg_window / 64 + (64 << 10))
}

/// Capacity of a raw segment `Vec` cut by `read_next_segment`: `fill_pending` grows it by
/// doubling up to one byte past the window, then by one 64 KiB read.
#[cfg(any(feature = "cc", feature = "cb"))]
const fn high_raw_capacity(seg_window: usize) -> usize {
    seg_window.saturating_add(1).saturating_mul(2).saturating_add(64 << 10)
}

/// What a High or Balanced pipeline holds: each worker at most `per_worker`, up to `workers + 1`
/// segments of `item` bytes queued or finished outside the workers, and `shared` once.
#[cfg(any(feature = "cc", feature = "cb"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HighFootprint {
    per_worker: usize,
    item: usize,
    shared: usize,
}

#[cfg(any(feature = "cc", feature = "cb"))]
impl HighFootprint {
    /// Bound with `workers` workers, `None` past `usize::MAX`. One worker (the sequential path)
    /// keeps no pipeline.
    fn total(&self, workers: usize) -> Option<usize> {
        let pipeline = if workers <= 1 {
            0
        } else {
            workers.checked_add(1)?.checked_mul(self.item)?
        };
        workers
            .checked_mul(self.per_worker)?
            .checked_add(pipeline)?
            .checked_add(self.shared)
    }

    /// Most workers, up to `max_workers`, whose total stays within `max_mem`; at least 1.
    /// Saturated parts (`usize::MAX`) never fit beside another worker.
    fn workers(&self, max_workers: usize, max_mem: usize) -> usize {
        (2..=max_workers.max(1))
            .take_while(|&w| self.total(w).is_some_and(|t| t <= max_mem && t != usize::MAX))
            .last()
            .unwrap_or(1)
    }
}

/// Worker count and footprint of a High encode.
#[cfg(feature = "cc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HighEncodeSchedule {
    workers: usize,
    footprint: HighFootprint,
    /// Longest transformed segment `per_worker` covers; a longer one runs alone.
    max_transformed: usize,
}

#[cfg(feature = "cc")]
fn high_encode_schedule(
    max_workers: usize,
    max_mem: usize,
    worker_budget: usize,
    level: i32,
    seg_window: usize,
) -> HighEncodeSchedule {
    let max_transformed = high_transformed_cap(seg_window);
    let raw = high_raw_capacity(seg_window);
    let transform = raw
        .saturating_add(seg_window.saturating_mul(HIGH_FWD_TRANSFORM_FACTOR))
        .saturating_add(HIGH_TRANSFORM_FIXED);
    let codec = uz_models::cc::encode_reservation(worker_budget, level, max_transformed);
    let footprint = HighFootprint {
        per_worker: transform.max(codec).saturating_add(HIGH_WORKER_FIXED),
        // A queued raw segment or a finished payload waiting for the writer.
        item: raw.max(max_transformed.saturating_add(HIGH_PAYLOAD_SLACK)),
        // The reader's carry buffer.
        shared: raw.saturating_add(HIGH_MAIN_FIXED),
    };
    HighEncodeSchedule {
        workers: footprint.workers(max_workers, max_mem),
        footprint,
        max_transformed,
    }
}

/// High encode worker count for `options` with the plans of `worker_budget`.
#[cfg(feature = "cc")]
fn high_encode_workers(options: &ArchiveOptions, worker_budget: usize) -> usize {
    let seg_window = options
        .segment_bytes
        .min(max_segment_window_for_budget(worker_budget));
    high_encode_schedule(
        clamp_workers(options.threads),
        options.max_mem_bytes,
        worker_budget,
        options.level,
        seg_window,
    )
    .workers
}

#[cfg(not(feature = "cc"))]
fn high_encode_workers(_: &ArchiveOptions, _: usize) -> usize {
    1
}

/// Plan budget of High segments: `worker_budget`, capped so that one worker (the codec within
/// the plan's room, its fixed allocations) and the reader buffer fit `max_mem_bytes` together.
/// The plan's own I/O scratch (1/16 of it) is smaller than the reader buffer below about
/// 210 MiB with 4 MiB segments. The cap applies only while the capped plan still holds the
/// segment window, so segment boundaries never change; it depends on the options alone.
#[cfg(feature = "cc")]
fn high_plan_budget(options: &ArchiveOptions, worker_budget: usize) -> usize {
    let seg_window = options
        .segment_bytes
        .min(max_segment_window_for_budget(worker_budget));
    let side = high_raw_capacity(seg_window)
        .saturating_add(HIGH_MAIN_FIXED)
        .saturating_add(HIGH_WORKER_FIXED);
    match options.max_mem_bytes.checked_sub(side) {
        Some(cap) if cap < worker_budget && max_segment_window_for_budget(cap) >= seg_window => cap,
        _ => worker_budget,
    }
}

#[cfg(not(feature = "cc"))]
fn high_plan_budget(_: &ArchiveOptions, worker_budget: usize) -> usize {
    worker_budget
}

/// Segment windows `select_high_segment_bytes` tries, largest first.
#[cfg(feature = "cc")]
const HIGH_IMPLICIT_WINDOWS: [usize; 3] = [32 << 20, 16 << 20, 8 << 20];

/// Worker cap of the implicit window choice: more than any machine runs, so that the choice
/// depends on the options alone and never on `threads` or the host.
#[cfg(feature = "cc")]
const HIGH_WINDOW_WORKER_CAP: usize = 256;

/// What a High encode and decode under `max_mem_bytes` would get with `seg`-byte segments:
/// `(window, profiles, encode workers, decode workers)`, or `None` when the complete bound of
/// those workers would exceed `max_mem_bytes` (a single worker is otherwise always allowed).
/// `profiles` are the highest profile of a short segment and that of a segment that fills the
/// window (its plan has the same room, but the longer segment needs more of it).
#[cfg(feature = "cc")]
fn high_window_outcome(level: i32, max_mem_bytes: usize, seg: usize) -> Option<(usize, (i32, i32), usize, usize)> {
    let opts = ArchiveOptions {
        tier: Tier::High,
        level,
        max_mem_bytes,
        segment_bytes: seg,
        threads: 1,
        write_index: true,
        bypass_high_entropy: true,
    };
    let budget = high_plan_budget(&opts, worker_budget_for_tier(Tier::High, level, max_mem_bytes, seg));
    let window = seg.min(max_segment_window_for_budget(budget));
    let enc = high_encode_schedule(HIGH_WINDOW_WORKER_CAP, max_mem_bytes, budget, level, window);
    let hdr = ArchiveHeader {
        version: CONTAINER_VERSION,
        flags: 0,
        max_mem_bytes: max_mem_bytes as u64,
        default_seg_bytes: u32::try_from(seg).ok()?,
        total_orig_bytes_hint: None,
    };
    let dec = HighDecodeSchedule::new(HIGH_WINDOW_WORKER_CAP, max_mem_bytes, &hdr, level);
    let fits = |total: Option<usize>| total.is_some_and(|t| t <= max_mem_bytes);
    let full = enc.max_transformed;
    let full_plan = MemoryPlan::compute(budget, full, StreamKind::Generic, Tier::High);
    let full_profile = (1..=level.clamp(1, 9))
        .rev()
        .find(|&l| uz_models::cc::encode_fits(&full_plan, full, l))
        .unwrap_or(0);
    let profiles = (uz_models::cc::max_profile(budget, level), full_profile);
    (fits(enc.footprint.total(enc.workers)) && fits(dec.footprint.total(dec.workers)))
        .then_some((window, profiles, enc.workers, dec.workers))
}

/// Implicit segment window of High level `level` under `max_mem_bytes`: the largest of 32, 16
/// and 8 MiB that keeps everything the default 4 MiB window gets, else that default.
///
/// Only where 4 MiB segments already encode and decode one at a time: there a longer window
/// costs no parallelism. With two workers or more, fewer and longer segments leave a worker idle
/// at the end of a file (webster at 1024 MiB: 8 MiB windows cut 4.4 % of the bytes but took
/// 10 % longer to encode and 7 % longer to decode). Kept means the same highest profiles for
/// short and full-length segments (no fallback to a lower one because a segment is longer), one
/// worker each way, its complete bound within `max_mem_bytes` in both directions, and a plan
/// that holds the whole window. Depends on the options alone, so 1T and NT agree.
#[cfg(feature = "cc")]
pub fn select_high_segment_bytes(level: i32, max_mem_bytes: usize) -> usize {
    match high_window_outcome(level, max_mem_bytes, DEFAULT_SEGMENT_BYTES) {
        Some((_, profile, 1, 1)) => HIGH_IMPLICIT_WINDOWS
            .into_iter()
            .find(|&seg| {
                high_window_outcome(level, max_mem_bytes, seg)
                    .is_some_and(|(w, p, e, d)| w == seg && p == profile && (e, d) == (1, 1))
            })
            .unwrap_or(DEFAULT_SEGMENT_BYTES),
        _ => DEFAULT_SEGMENT_BYTES,
    }
}

/// Without the High codec there is nothing to size: the default window.
#[cfg(not(feature = "cc"))]
pub fn select_high_segment_bytes(_: i32, _: usize) -> usize {
    DEFAULT_SEGMENT_BYTES
}

/// Lets High/Balanced workers code side by side while their segments fit the bound they were
/// counted for, and makes a longer one wait for the others and run alone.
#[cfg(any(feature = "cc", feature = "cb"))]
struct HighGate {
    lock: std::sync::RwLock<()>,
    max_transformed: usize,
}

#[cfg(any(feature = "cc", feature = "cb"))]
enum HighGuard<'a> {
    Shared(#[allow(dead_code)] std::sync::RwLockReadGuard<'a, ()>),
    Alone(#[allow(dead_code)] std::sync::RwLockWriteGuard<'a, ()>),
}

#[cfg(any(feature = "cc", feature = "cb"))]
impl HighGate {
    fn enter(&self, transformed_len: usize) -> HighGuard<'_> {
        if transformed_len <= self.max_transformed {
            HighGuard::Shared(self.lock.read().unwrap_or_else(PoisonError::into_inner))
        } else {
            HighGuard::Alone(self.lock.write().unwrap_or_else(PoisonError::into_inner))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Balanced (`cb`) worker count from the complete memory bound (#305)
// ---------------------------------------------------------------------------------------------
// `worker_budget_for_tier` stays unchanged so `MemoryPlan` (and archive bytes) never change;
// Balanced derives its worker count from the real codec + transform footprint instead of 18x.

/// Balanced forward transform peak beside `raw` (`high_raw_capacity` already holds 2x `seg`):
/// measured worst case is 4.00x total on 4/24 MiB segments across 7 corpora (`sao`, `x-ray`),
/// so `raw + 6x seg` reserves 8x `seg` (2x measured worst case, also above High's 7.29x).
#[cfg(feature = "cb")]
const CB_FWD_TRANSFORM_FACTOR: usize = 6;
/// Balanced inverse transform peak beside payload and transformed buffer (measured worst 1.10x).
#[cfg(feature = "cb")]
const CB_INV_TRANSFORM_FACTOR: usize = 4;
/// Fixed transform scratch beside the per-byte part.
#[cfg(feature = "cb")]
const CB_TRANSFORM_FIXED: usize = 1 << 20;

#[cfg(feature = "cb")]
fn cb_encode_schedule(max_workers: usize, max_mem: usize, level: i32, seg_window: usize) -> HighEncodeSchedule {
    let max_transformed = high_transformed_cap(seg_window);
    let raw = high_raw_capacity(seg_window);
    let transform = raw
        .saturating_add(seg_window.saturating_mul(CB_FWD_TRANSFORM_FACTOR))
        .saturating_add(CB_TRANSFORM_FIXED);
    let codec = uz_models::cb::encode_reservation(level, max_transformed);
    let footprint = HighFootprint {
        per_worker: transform.max(codec).saturating_add(HIGH_WORKER_FIXED),
        item: raw.max(max_transformed.saturating_add(HIGH_PAYLOAD_SLACK)),
        shared: raw.saturating_add(HIGH_MAIN_FIXED),
    };
    HighEncodeSchedule {
        workers: footprint.workers(max_workers, max_mem),
        footprint,
        max_transformed,
    }
}

#[cfg(feature = "cb")]
fn cb_encode_workers_mem(options: &ArchiveOptions, worker_budget: usize, max_mem: usize) -> usize {
    let seg_window = options
        .segment_bytes
        .min(max_segment_window_for_budget(worker_budget));
    cb_encode_schedule(clamp_workers(options.threads), max_mem, options.level, seg_window).workers
}

#[cfg(not(feature = "cb"))]
fn cb_encode_workers_mem(_: &ArchiveOptions, _: usize, _: usize) -> usize {
    1
}

/// Worker count and per-worker bound of a Balanced decode, derived from the archive header.
#[cfg(feature = "cb")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CbDecodeSchedule {
    pub(crate) workers: usize,
    footprint: HighFootprint,
}

#[cfg(feature = "cb")]
impl CbDecodeSchedule {
    fn new(max_workers: usize, pool_mem: usize, archive_hdr: &ArchiveHeader, level: i32) -> Self {
        let seg = archive_hdr.default_seg_bytes as usize;
        let transformed = high_transformed_cap(seg);
        let payload = transformed.saturating_add(HIGH_PAYLOAD_SLACK);
        let per_worker = Self::need(level, payload, transformed, seg);
        let footprint = HighFootprint {
            per_worker,
            item: payload.max(seg),
            shared: HIGH_MAIN_FIXED,
        };
        Self {
            workers: footprint.workers(max_workers, pool_mem),
            footprint,
        }
    }

    fn need(level: i32, payload: usize, transformed: usize, orig: usize) -> usize {
        let codec = uz_models::cb::decode_reservation(level, transformed.max(payload));
        let inverse = payload
            .saturating_add(transformed)
            .saturating_add(orig.saturating_mul(CB_INV_TRANSFORM_FACTOR))
            .saturating_add(CB_TRANSFORM_FIXED);
        codec.max(inverse).saturating_add(HIGH_WORKER_FIXED)
    }

    pub(crate) fn fits(&self, header: &SegmentHeader, payload: &[u8]) -> bool {
        if header.tier != Tier::Balanced {
            return false;
        }
        let orig = header.orig_len as usize;
        if payload.len() > self.footprint.item || orig > self.footprint.item {
            return false;
        }
        if (header.flags & SEG_FLAG_BYPASS_STORE) != 0 {
            return true;
        }
        Self::need(i32::from(header.level), payload.len(), header.transformed_len as usize, orig)
            <= self.footprint.per_worker
    }
}

#[cfg(feature = "cb")]
pub(crate) fn cb_decode_schedule(
    header: &SegmentHeader,
    payload: &[u8],
    archive_hdr: &ArchiveHeader,
    pool_mem: usize,
    threads: usize,
) -> Option<CbDecodeSchedule> {
    if header.tier != Tier::Balanced || !cfg!(feature = "multi-thread") {
        return None;
    }
    let c = CbDecodeSchedule::new(clamp_workers(threads), pool_mem, archive_hdr, i32::from(header.level));
    c.fits(header, payload).then_some(c)
}

#[cfg(not(feature = "cb"))]
#[allow(dead_code)]
pub(crate) struct CbDecodeSchedule {
    pub(crate) workers: usize,
}

#[cfg(not(feature = "cb"))]
#[allow(dead_code)]
impl CbDecodeSchedule {
    pub(crate) fn fits(&self, _: &SegmentHeader, _: &[u8]) -> bool {
        false
    }
}

#[cfg(not(feature = "cb"))]
pub(crate) fn cb_decode_schedule(
    _: &SegmentHeader,
    _: &[u8],
    _: &ArchiveHeader,
    _: usize,
    _: usize,
) -> Option<CbDecodeSchedule> {
    None
}

/// The High decode schedule of an archive whose first segment is `header`, or `None` when the
/// archive is not High or that segment does not fit a slot (then everything decodes in turn).
#[cfg(feature = "cc")]
pub(crate) fn high_decode_schedule(
    header: &SegmentHeader,
    payload: &[u8],
    archive_hdr: &ArchiveHeader,
    pool_mem: usize,
    threads: usize,
) -> Option<HighDecodeSchedule> {
    if header.tier != Tier::High || !cfg!(feature = "multi-thread") {
        return None;
    }
    let h = HighDecodeSchedule::new(clamp_workers(threads), pool_mem, archive_hdr, i32::from(header.level));
    h.fits(header, payload).then_some(h)
}

#[cfg(not(feature = "cc"))]
pub(crate) fn high_decode_schedule(
    _: &SegmentHeader,
    _: &[u8],
    _: &ArchiveHeader,
    _: usize,
    _: usize,
) -> Option<HighDecodeSchedule> {
    None
}

// Without `cc` no High segment is coded or decoded: these stand-ins are never built.
#[cfg(not(feature = "cc"))]
#[allow(dead_code)]
pub(crate) struct HighDecodeSchedule {
    pub(crate) workers: usize,
}

#[cfg(not(feature = "cc"))]
#[allow(dead_code)]
impl HighDecodeSchedule {
    pub(crate) fn fits(&self, _: &SegmentHeader, _: &[u8]) -> bool {
        false
    }
}

#[cfg(not(any(feature = "cc", feature = "cb")))]
#[allow(dead_code)]
struct HighGate;

#[cfg(not(any(feature = "cc", feature = "cb")))]
#[allow(dead_code)]
impl HighGate {
    fn enter(&self, _: usize) {}
}

/// Worker count and per-worker bound of a High decode, derived from the archive header alone
/// (never from the first segment, which may be stored).
#[cfg(feature = "cc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HighDecodeSchedule {
    pub(crate) workers: usize,
    /// `item` is the largest payload or restored segment the pipeline is sized for.
    footprint: HighFootprint,
}

#[cfg(feature = "cc")]
impl HighDecodeSchedule {
    fn new(max_workers: usize, pool_mem: usize, archive_hdr: &ArchiveHeader, level: i32) -> Self {
        let seg = archive_hdr.default_seg_bytes as usize;
        let enc_max_mem = usize::try_from(archive_hdr.max_mem_bytes)
            .unwrap_or(usize::MAX)
            .max(MIN_MAX_MEM_BYTES);
        // The plan the encoder chose profiles under, hence the highest one it could record.
        let selection = worker_budget_for_tier(Tier::High, level, enc_max_mem, seg);
        let max_profile = uz_models::cc::max_profile(selection, level);
        let transformed = high_transformed_cap(seg);
        let payload = transformed.saturating_add(HIGH_PAYLOAD_SLACK);
        let per_worker = (0..=max_profile)
            .map(|l| Self::need(l, payload, transformed, seg))
            .fold(0, usize::max);
        let footprint = HighFootprint {
            per_worker,
            item: payload.max(seg),
            shared: HIGH_MAIN_FIXED,
        };
        Self {
            workers: footprint.workers(max_workers, pool_mem),
            footprint,
        }
    }

    /// What decoding one segment holds: its payload throughout, then the codec (model and
    /// output) or the inverse transform (its input and output).
    fn need(profile: i32, payload: usize, transformed: usize, orig: usize) -> usize {
        let codec = uz_models::cc::decode_bytes(profile, transformed, payload);
        let inverse = payload
            .saturating_add(transformed)
            .saturating_add(orig.saturating_mul(HIGH_INV_TRANSFORM_FACTOR))
            .saturating_add(HIGH_TRANSFORM_FIXED);
        codec.max(inverse).saturating_add(HIGH_WORKER_FIXED)
    }

    /// Whether a segment fits a worker slot: its recorded profile (read from the payload, never
    /// lowered) and its real lengths stay within what the slots were counted for.
    pub(crate) fn fits(&self, header: &SegmentHeader, payload: &[u8]) -> bool {
        if header.tier != Tier::High {
            return false;
        }
        let orig = header.orig_len as usize;
        if payload.len() > self.footprint.item || orig > self.footprint.item {
            return false;
        }
        if (header.flags & SEG_FLAG_BYPASS_STORE) != 0 {
            return true;
        }
        // An unreadable profile is charged as the largest; its decoder reports the error.
        let profile = uz_models::cc::recorded_profile(payload).map_or(9, |l| l.clamp(0, 9));
        Self::need(profile, payload.len(), header.transformed_len as usize, orig) <= self.footprint.per_worker
    }
}

/// Maximum raw segment window that leaves room for `MemoryPlan` I/O scratch, model tables, and
/// small transform headers.
fn max_segment_window_for_budget(worker_budget: usize) -> usize {
    let io_scratch = (worker_budget / 16)
        .clamp(256 << 10, 64 << 20)
        .min(worker_budget / 4);
    let after_io = worker_budget.saturating_sub(io_scratch);
    let half = (after_io / 2).min(MAX_SEGMENT_BYTES);
    if half > 8192 {
        half - 4096
    } else {
        half.max(1)
    }
}

/// Computes `(active_workers, worker_budget, max_in_flight)` bounded by `max_mem_bytes`.
fn encode_schedule(options: &ArchiveOptions) -> (usize, usize, usize) {
    let worker_budget = worker_budget_for_tier(
        options.tier,
        options.level,
        options.max_mem_bytes,
        options.segment_bytes,
    );
    // Whatever the thread count or build features, so archives stay identical.
    let worker_budget = if options.tier == Tier::High {
        high_plan_budget(options, worker_budget)
    } else {
        worker_budget
    };
    let active_workers = if options.tier == Tier::Hutter1T || !cfg!(feature = "multi-thread") {
        1
    } else if cfg!(feature = "cc") && options.tier == Tier::High {
        // High keeps `worker_budget` for its plans (profiles, archive bytes) and takes its
        // worker count from the complete bound of what those plans may select.
        high_encode_workers(options, worker_budget)
    } else if cfg!(feature = "cb") && options.tier == Tier::Balanced {
        // Balanced keeps `worker_budget` for `MemoryPlan` (archive bytes) and derives its
        // worker count from the complete codec + transform footprint (#305).
        cb_encode_workers_mem(options, worker_budget, options.max_mem_bytes)
    } else {
        let mem_slots = (options.max_mem_bytes / worker_budget.max(1)).max(1);
        clamp_workers(options.threads).min(mem_slots)
    };
    let max_in_flight = if active_workers <= 1 {
        1
    } else {
        active_workers.saturating_add(1)
    };
    (active_workers, worker_budget, max_in_flight)
}

/// Memory under the ceiling that the workers of a Turbo archive (levels 5..=9) leave to the
/// helper threads of the codec (`SpareThreads::try_take_mem`).
#[derive(Debug, Default)]
struct HelperMemory {
    /// Free from the start.
    slack: usize,
    /// Free later, once per worker that has no segment left to code.
    per_worker: usize,
}

impl HelperMemory {
    /// `max_mem` holds `slots` workers, and `workers` of them start: fewer when the whole input
    /// is in memory and has fewer segments.
    ///
    /// With a segment in every slot, `waiting` more are held outside the workers, one of them
    /// being read. Without, nothing waits.
    fn of_turbo(
        max_mem: usize,
        workers: usize,
        slots: usize,
        worker_budget: usize,
        seg_window: usize,
        waiting: usize,
    ) -> Self {
        let waiting = if workers < slots { 0 } else { waiting };
        let used = workers
            .saturating_mul(worker_budget)
            .saturating_add(waiting.saturating_mul(seg_window))
            // Coordinator state, I/O buffers and thread stacks.
            .saturating_add(4 << 20);
        // The last payload of a worker may wait for its turn to be written: a stored segment
        // keeps its raw buffer, two windows at most. And what the workers have on paper above
        // the ceiling is not there to lend.
        let kept = seg_window
            .saturating_mul(2)
            .saturating_add(used.saturating_sub(max_mem));
        Self {
            slack: max_mem.saturating_sub(used),
            per_worker: worker_budget.saturating_sub(kept),
        }
    }
}

/// Helper threads that make up for one Turbo worker: each makes its segment 1.25 to 1.38 times as
/// fast (exp cl-mt-event-helper-pool).
const HELPERS_FOR_A_WORKER: usize = 4;

/// Whether a long Turbo archive (levels 5..=9) is coded faster with one worker less than the
/// `slots` that `max_mem` holds: its budget pays for `HELPERS_FOR_A_WORKER` more helpers at
/// least, and as many threads have no segment. So never with fewer than five slots, nor where
/// the threads set the number of workers, nor where the memory left over pays for helpers anyway,
/// nor where the segments are too short to keep a helper busy.
///
/// It decides how many workers run, not their budget: the archive stays the same.
fn helpers_beat_a_worker(
    options: &ArchiveOptions,
    max_mem: usize,
    slots: usize,
    worker_budget: usize,
    seg_window: usize,
) -> bool {
    #[cfg(feature = "cl")]
    let helper_bytes = uz_models::cl::turbo_helper_bytes(options.level, seg_window);
    #[cfg(not(feature = "cl"))]
    let helper_bytes: Option<usize> = None;
    let Some(helper_bytes) = helper_bytes else { return false };
    let threads = clamp_workers(options.threads);
    let helpers = |workers: usize| {
        // One segment more than the slots is in memory by then, and one is being read.
        let waiting = slots + 2 - workers;
        let mem = HelperMemory::of_turbo(max_mem, workers, workers, worker_budget, seg_window, waiting);
        (mem.slack / helper_bytes).min(workers).min(threads.saturating_sub(workers))
    };
    helpers(slots - 1) >= helpers(slots) + HELPERS_FOR_A_WORKER
}

fn ensure_tier_enabled(tier: Tier) -> Result<()> {
    let enabled = match tier {
        Tier::Turbo => cfg!(feature = "cl"),
        Tier::Balanced => cfg!(feature = "cb"),
        Tier::High => cfg!(feature = "cc"),
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => cfg!(feature = "cm"),
    };
    if enabled {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "tier {tier:?} is not enabled in this build"
        )))
    }
}

fn encode_tier_payload(
    data: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    #[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
    {
        uz_models::encode_for_tier_shared(data, desc, plan, level, spare)
    }
    #[cfg(not(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
    {
        let _ = (data, desc, level, spare);
        Err(Error::Unsupported(format!(
            "tier {:?} is not enabled in this build",
            plan.tier
        )))
    }
}

fn decode_tier_payload(
    payload: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    #[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
    {
        uz_models::decode_for_tier_shared(payload, desc, plan, level, spare)
    }
    #[cfg(not(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
    {
        let _ = (payload, desc, level, spare);
        Err(Error::Unsupported(format!(
            "tier {:?} is not enabled in this build",
            plan.tier
        )))
    }
}

#[inline]
fn lock_unpoison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[inline]
fn wait_unpoison<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

/// Fills `buf` from `reader` until `buf.len() >= target` or EOF. Returns `true` if EOF was reached.
fn fill_pending<R: Read>(reader: &mut R, buf: &mut Vec<u8>, target: usize) -> Result<bool> {
    if buf.len() >= target {
        return Ok(false);
    }
    let mut scratch = [0u8; 65536];
    while buf.len() < target {
        let want = (target - buf.len()).min(scratch.len());
        match reader.read(&mut scratch[..want]) {
            Ok(0) => return Ok(true),
            Ok(n) => {
                if buf.capacity() - buf.len() < n {
                    // Doubles, but ends at the target: a budget counts one window for a segment.
                    let (left, double) = (target - buf.len(), buf.len().max(scratch.len()));
                    buf.reserve_exact(if double < left / 2 { double } else { left });
                }
                buf.extend_from_slice(&scratch[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(false)
}

/// Reads and cuts the next natural segment from `reader`, carrying trailing bytes in `pending`.
fn read_next_segment<R: Read>(
    reader: &mut R,
    pending: &mut Vec<u8>,
    eof: &mut bool,
    seg_window: usize,
) -> Result<Option<(Vec<u8>, ScanResult)>> {
    if !*eof {
        // Read one byte past `seg_window` so `</page>\n` ending at `seg_window` can be detected.
        let target = seg_window.saturating_add(1);
        *eof = fill_pending(reader, pending, target)?;
    }
    if pending.is_empty() {
        return Ok(None);
    }
    let scan = scan_segment_windowed(pending, seg_window);
    let cut = scan.recommended_cut.max(1).min(pending.len());
    let carry = if cut < pending.len() {
        pending.split_off(cut)
    } else {
        Vec::new()
    };
    let segment = std::mem::replace(pending, carry);
    Ok(Some((segment, scan)))
}

struct EncodedSegment {
    header: SegmentHeader,
    payload: Vec<u8>,
}

/// Identity of a raw segment: length and CRC-32 of its original bytes.
#[derive(Clone, Copy)]
struct SegmentOrigin {
    orig_len: u32,
    orig_crc32: u32,
}

impl SegmentOrigin {
    fn of(raw: &[u8]) -> Result<Self> {
        let orig_len = u32::try_from(raw.len())
            .map_err(|_| Error::InvalidInput("segment length exceeds u32::MAX".into()))?;
        Ok(Self {
            orig_len,
            orig_crc32: crc32(raw),
        })
    }
}

/// The verbatim record of a high-entropy segment.
fn bypass_segment(raw: Vec<u8>, scan: &ScanResult, origin: SegmentOrigin, options: &ArchiveOptions) -> EncodedSegment {
    let mut desc = StreamDescriptor::generic(scan.kind);
    desc.record_stride = scan.record_stride;
    let header = SegmentHeader {
        orig_len: origin.orig_len,
        transformed_len: origin.orig_len,
        stored_len: origin.orig_len,
        orig_crc32: origin.orig_crc32,
        tier: options.tier,
        level: options.level as i8,
        flags: SEG_FLAG_BYPASS_STORE,
        desc,
    };
    EncodedSegment {
        header,
        payload: raw,
    }
}

/// Codes transformed bytes with the tier codec under the worker's memory plan.
#[allow(clippy::too_many_arguments)]
fn code_segment(
    transformed: Vec<u8>,
    desc: StreamDescriptor,
    flags: u8,
    origin: SegmentOrigin,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    gate: Option<&HighGate>,
) -> Result<EncodedSegment> {
    let transformed_len = u32::try_from(transformed.len())
        .map_err(|_| Error::InvalidInput("transformed segment exceeds u32::MAX".into()))?;
    let plan = MemoryPlan::compute(worker_budget, transformed.len(), desc.kind, options.tier);
    // The plan (hence the profile) never depends on the gate: only when the segment runs does.
    let _running = gate.map(|g| g.enter(transformed.len()));
    let payload = encode_tier_payload(&transformed, &desc, &plan, options.level, spare)?;
    let stored_len = u32::try_from(payload.len())
        .map_err(|_| Error::InvalidInput("compressed segment exceeds u32::MAX".into()))?;

    let header = SegmentHeader {
        orig_len: origin.orig_len,
        transformed_len,
        stored_len,
        orig_crc32: origin.orig_crc32,
        tier: options.tier,
        level: options.level as i8,
        flags,
        desc,
    };
    Ok(EncodedSegment { header, payload })
}

fn encode_one_segment(
    raw: Vec<u8>,
    scan: ScanResult,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    gate: Option<&HighGate>,
) -> Result<EncodedSegment> {
    let origin = SegmentOrigin::of(&raw)?;
    if options.bypass_high_entropy && scan.is_high_entropy {
        return Ok(bypass_segment(raw, &scan, origin, options));
    }

    // Use 1 internal thread per segment worker so parallel segments do not oversubscribe CPU
    // and `1T == NT` remains bit-exact.
    let (transformed, desc, flags) = match dict {
        None => {
            let (t, d) = apply_owned_mt_level(raw, options.tier, scan.kind, 1, options.level);
            (t, d, 0)
        }
        Some(dict) => match apply_owned_staged(raw, options.tier, scan.kind, 1, options.level) {
            Staged::Done(t, d) => (t, d, 0),
            Staged::Pw(pending) => {
                let (t, d, used) = pending.finish(Some(dict));
                (t, d, if used { SEG_FLAG_SHARED_WRT_DICT } else { 0 })
            }
        },
    };
    code_segment(transformed, desc, flags, origin, options, worker_budget, spare, gate)
}

// ---------------------------------------------------------------------------------------------
// Shared `pred_wrt` dictionary: lookahead and gate
// ---------------------------------------------------------------------------------------------

/// Turbo and Balanced archives with at least this memory ceiling may carry a shared dictionary.
const SHARED_DICT_MIN_MEM: usize = 64 << 20;
/// Raw bytes the lookahead buffers when segments are small (up to 4 segments).
const SHARED_DICT_LOOKAHEAD_BYTES: usize = 16 << 20;

/// Number of leading segments buffered to decide on a shared `pred_wrt` dictionary, or 0 when
/// the archive cannot use one. It depends only on the options (never on `threads`).
///
/// Up to 4 segments while they fit in 16 MiB; otherwise 2 segments when two windows fit in
/// half the memory ceiling (`-s 16 -m 256`, `-s 24 -m 900`).
fn shared_dict_lookahead(options: &ArchiveOptions, seg_window: usize) -> usize {
    if !matches!(options.tier, Tier::Turbo | Tier::Balanced)
        || options.max_mem_bytes < SHARED_DICT_MIN_MEM
        || seg_window == 0
    {
        return 0;
    }
    let by_bytes = (SHARED_DICT_LOOKAHEAD_BYTES / seg_window).min(4);
    if by_bytes >= 2 {
        by_bytes
    } else if seg_window.saturating_mul(2) <= options.max_mem_bytes / 2 {
        2
    } else {
        0
    }
}

/// Runs `f` over `items` on up to `slots` scoped threads; results keep the input order, so
/// the output never depends on `slots`. Stops at the first error (in input order).
fn par_map<T, R, F>(items: Vec<T>, slots: usize, f: F) -> Result<Vec<R>>
where
    T: Send,
    R: Send,
    F: Fn(T) -> Result<R> + Sync,
{
    let n = items.len();
    if slots <= 1 || n <= 1 {
        return items.into_iter().map(f).collect();
    }
    let queue = Mutex::new(items.into_iter().enumerate().collect::<VecDeque<_>>());
    let results: Mutex<Vec<Option<Result<R>>>> = Mutex::new((0..n).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..slots.min(n) {
            scope.spawn(|| loop {
                let Some((i, item)) = lock_unpoison(&queue).pop_front() else {
                    break;
                };
                let r = f(item);
                lock_unpoison(&results)[i] = Some(r);
            });
        }
    });
    results
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .into_iter()
        .map(|r| r.unwrap_or_else(|| Err(Error::InvalidInput("lookahead worker did not finish".into()))))
        .collect()
}

/// A lookahead segment after its transform, before coding.
enum Prepared {
    /// Final record (high-entropy bypass).
    Coded(EncodedSegment),
    /// Transform without a `pred_wrt` layer.
    Done(Vec<u8>, StreamDescriptor, SegmentOrigin),
    /// Transform stopped at its `pred_wrt` layer.
    Pw(PwPending, SegmentOrigin),
}

fn prepare_segment(raw: Vec<u8>, scan: ScanResult, options: &ArchiveOptions) -> Result<Prepared> {
    let origin = SegmentOrigin::of(&raw)?;
    if options.bypass_high_entropy && scan.is_high_entropy {
        return Ok(Prepared::Coded(bypass_segment(raw, &scan, origin, options)));
    }
    Ok(match apply_owned_staged(raw, options.tier, scan.kind, 1, options.level) {
        Staged::Done(t, d) => Prepared::Done(t, d, origin),
        Staged::Pw(pending) => Prepared::Pw(pending, origin),
    })
}

/// Prepared work item for one segment entering the single coding pass.
enum SegmentWork {
    Raw(Vec<u8>, ScanResult),
    Prepared {
        data: Vec<u8>,
        desc: StreamDescriptor,
        flags: u8,
        origin: SegmentOrigin,
    },
    Bypass(EncodedSegment),
}

fn run_segment_work(
    work: SegmentWork,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    gate: Option<&HighGate>,
) -> Result<EncodedSegment> {
    let _busy = spare.enter();
    match work {
        SegmentWork::Raw(raw, scan) => encode_one_segment(raw, scan, options, worker_budget, spare, dict, gate),
        SegmentWork::Prepared {
            data,
            desc,
            flags,
            origin,
        } => code_segment(data, desc, flags, origin, options, worker_budget, spare, gate),
        SegmentWork::Bypass(seg) => Ok(seg),
    }
}

/// Result of lookahead transform preparation: ordered work items for the leading segments,
/// plus the archive dictionary and its serialized record when accepted.
struct LookaheadPrepared {
    work: VecDeque<SegmentWork>,
    dict: Option<(SharedPwDict, Vec<u8>)>,
}

/// Codes the shared dictionary record at the archive's tier and level (verbatim when coding
/// does not shrink it).
fn shared_dict_record(dict: &SharedPwDict, options: &ArchiveOptions, worker_budget: usize) -> Result<Vec<u8>> {
    let raw = dict.as_bytes();
    if raw.is_empty() || raw.len() > MAX_SHARED_DICT_BYTES {
        return Err(Error::InvalidInput("shared dictionary size out of range".into()));
    }
    let desc = shared_dict_descriptor();
    let plan = MemoryPlan::compute(worker_budget, raw.len(), desc.kind, options.tier);
    let coded = encode_tier_payload(raw, &desc, &plan, options.level, &SpareThreads::new(0))?;
    let (dict_flags, stored) = if coded.len() < raw.len() {
        (0, &coded[..])
    } else {
        (SHARED_DICT_FLAG_RAW, raw)
    };
    let header = SharedDictHeader {
        dict_id: 0,
        dict_kind: DICT_KIND_PRED_WRT,
        codec_tier: options.tier,
        codec_level: options.level as i8,
        dict_flags,
        raw_len: raw.len() as u32,
        stored_len: stored.len() as u32,
        raw_crc32: crc32(raw),
    };
    shared_dict_record_bytes(&header, stored)
}

/// Descriptor the dictionary bytes are coded and decoded under (not stored).
fn shared_dict_descriptor() -> StreamDescriptor {
    StreamDescriptor::generic(StreamKind::Text)
}

fn finish_local_work(prep: Prepared) -> SegmentWork {
    match prep {
        Prepared::Coded(seg) => SegmentWork::Bypass(seg),
        Prepared::Done(data, desc, origin) => SegmentWork::Prepared {
            data,
            desc,
            flags: 0,
            origin,
        },
        Prepared::Pw(pending, origin) => {
            let (data, desc) = pending.finish_local();
            SegmentWork::Prepared {
                data,
                desc,
                flags: 0,
                origin,
            }
        }
    }
}

/// Decides on a shared `pred_wrt` dictionary from the leading segments `raws` without coding
/// any segment twice.
///
/// The dictionary is built from the `pred_wrt` inputs of the segments whose transform selects
/// `pred_wrt` (at least 2 are needed). Qualifying segments run `shared_candidate` and are gated
/// on raw transformed-byte savings exceeding the serialized dictionary record header + raw
/// dictionary size, avoiding double CL/BWT passes before dispatching into the single coding pool.
fn shared_dict_lookahead_prepare(
    raws: Vec<(Vec<u8>, ScanResult)>,
    options: &ArchiveOptions,
    worker_budget: usize,
    slots: usize,
) -> Result<LookaheadPrepared> {
    let preps = par_map(raws, slots, |(raw, scan)| prepare_segment(raw, scan, options))?;
    let qualifying: Vec<&PwPending> = preps
        .iter()
        .filter_map(|p| match p {
            Prepared::Pw(pending, _) if pending.selects_pw() => Some(pending),
            _ => None,
        })
        .collect();
    let dict = match qualifying.first() {
        Some(first) if qualifying.len() >= 2 => {
            let cfg = first.config().clone();
            let same: Vec<&&PwPending> = qualifying.iter().filter(|p| *p.config() == cfg).collect();
            if same.len() >= 2 {
                let mut stats = Vec::with_capacity(same.iter().map(|p| p.pre().len()).sum());
                for p in &same {
                    stats.extend_from_slice(p.pre());
                }
                SharedPwDict::build(&stats, &cfg)
            } else {
                None
            }
        }
        _ => None,
    };

    let Some(d) = dict else {
        let work = preps.into_iter().map(finish_local_work).collect();
        return Ok(LookaheadPrepared { work, dict: None });
    };

    let d_ref = &d;
    let evaluated = par_map(preps, slots, |prep| {
        Ok(match prep {
            Prepared::Pw(pending, origin) => {
                let cand = pending.shared_candidate(d_ref).map(|(sdata, sdesc)| {
                    let base_len = pending.local_len().unwrap_or_else(|| pending.pre().len());
                    let saving = base_len.saturating_sub(sdata.len());
                    (sdata, sdesc, saving)
                });
                (Prepared::Pw(pending, origin), cand)
            }
            other => (other, None),
        })
    })?;

    let mut raw_savings = 0usize;
    let mut shared_count = 0usize;
    for (_, cand) in &evaluated {
        if let Some((_, _, saving)) = cand {
            shared_count += 1;
            raw_savings = raw_savings.saturating_add(*saving);
        }
    }

    let dict_threshold = d.as_bytes().len().saturating_add(1 + SHARED_DICT_HEADER_LEN);
    if shared_count >= 2 && raw_savings > dict_threshold {
        let work: VecDeque<SegmentWork> = evaluated
            .into_iter()
            .map(|(prep, cand)| match cand {
                Some((data, desc, _)) => {
                    let origin = match prep {
                        Prepared::Pw(_, origin) => origin,
                        Prepared::Done(_, _, origin) => origin,
                        Prepared::Coded(seg) => return SegmentWork::Bypass(seg),
                    };
                    SegmentWork::Prepared {
                        data,
                        desc,
                        flags: SEG_FLAG_SHARED_WRT_DICT,
                        origin,
                    }
                }
                None => finish_local_work(prep),
            })
            .collect();
        let record = shared_dict_record(&d, options, worker_budget)?;
        Ok(LookaheadPrepared {
            work,
            dict: Some((d, record)),
        })
    } else {
        let work = evaluated.into_iter().map(|(prep, _)| finish_local_work(prep)).collect();
        Ok(LookaheadPrepared { work, dict: None })
    }
}

/// Reads segments into `queued` until it holds `count` or the input ends.
fn read_ahead<R: Read>(
    queued: &mut VecDeque<(Vec<u8>, ScanResult)>,
    count: usize,
    reader: &mut R,
    pending: &mut Vec<u8>,
    eof: &mut bool,
    seg_window: usize,
) -> Result<()> {
    while queued.len() < count {
        match read_next_segment(reader, pending, eof, seg_window)? {
            Some(seg) => queued.push_back(seg),
            None => break,
        }
    }
    Ok(())
}

/// Pops the next prepared/buffered lookahead item, or reads the next raw segment from `reader`.
fn next_work<R: Read>(
    ahead_work: &mut VecDeque<SegmentWork>,
    queued: &mut VecDeque<(Vec<u8>, ScanResult)>,
    reader: &mut R,
    pending: &mut Vec<u8>,
    eof: &mut bool,
    seg_window: usize,
) -> Result<Option<SegmentWork>> {
    if let Some(w) = ahead_work.pop_front() {
        return Ok(Some(w));
    }
    if let Some((raw, scan)) = queued.pop_front() {
        return Ok(Some(SegmentWork::Raw(raw, scan)));
    }
    Ok(read_next_segment(reader, pending, eof, seg_window)?.map(|(raw, scan)| SegmentWork::Raw(raw, scan)))
}

struct StreamWriteTracker {
    archive_pos: u64,
    orig_offset: u64,
    global_crc32: u32,
    segments: Vec<SegmentSummary>,
}

impl StreamWriteTracker {
    fn new() -> Self {
        Self {
            archive_pos: ARCHIVE_HEADER_LEN as u64,
            orig_offset: 0,
            global_crc32: 0,
            segments: Vec::new(),
        }
    }

    fn emit_segment<W: Write>(&mut self, writer: &mut W, seg: EncodedSegment) -> Result<()> {
        let comp_offset = self.archive_pos;
        let written = write_segment_record(writer, &seg.header, &seg.payload)?;
        self.archive_pos = self
            .archive_pos
            .checked_add(written)
            .ok_or_else(|| Error::InvalidInput("archive byte offset overflow".into()))?;
        self.segments.push(SegmentSummary {
            orig_offset: self.orig_offset,
            comp_offset,
            orig_len: seg.header.orig_len,
            stored_len: seg.header.stored_len,
            tier: seg.header.tier,
            kind: seg.header.desc.kind,
            flags: seg.header.flags,
        });
        self.orig_offset = self
            .orig_offset
            .checked_add(u64::from(seg.header.orig_len))
            .ok_or_else(|| Error::InvalidInput("original byte count overflow".into()))?;
        self.global_crc32 = crc32_combine(
            self.global_crc32,
            seg.header.orig_crc32,
            u64::from(seg.header.orig_len),
        );
        Ok(())
    }
}

/// Streams uncompressed bytes from `reader`, compresses them into a segmented `UZv2` archive
/// written to `writer`, and returns complete archive metadata.
///
/// Works on arbitrary non-seekable streams and inputs larger than 4 GiB with bounded memory
/// governed by `options.max_mem_bytes`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for invalid options, [`Error::Unsupported`] if the requested
/// tier is disabled in this build, or [`Error::Io`] on stream read/write failure.
pub fn compress_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    options: &ArchiveOptions,
) -> Result<ArchiveInfo> {
    compress_with(reader, writer, options, &SpareThreads::new(clamp_workers(options.threads)))
}

/// [`compress_stream`] with its threads counted in `spare`.
fn compress_with<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    options: &ArchiveOptions,
    spare: &SpareThreads,
) -> Result<ArchiveInfo> {
    options.validate()?;
    ensure_tier_enabled(options.tier)?;

    let (mut active_workers, worker_budget, _) = encode_schedule(options);
    let seg_window = options
        .segment_bytes
        .min(max_segment_window_for_budget(worker_budget));
    // Parallel High/Balanced workers code side by side only segments their bound covers.
    #[cfg(any(feature = "cc", feature = "cb"))]
    let high_gate = (matches!(options.tier, Tier::High | Tier::Balanced) && active_workers > 1)
        .then(|| HighGate {
            lock: std::sync::RwLock::new(()),
            max_transformed: high_transformed_cap(seg_window),
        });
    #[cfg(not(any(feature = "cc", feature = "cb")))]
    let high_gate: Option<HighGate> = None;

    let mut pending = Vec::new();
    let mut input_eof = false;
    let mut queued: VecDeque<(Vec<u8>, ScanResult)> = VecDeque::new();

    // Turbo levels 5..=9 code a segment on two threads when the workers leave the memory for it.
    // Where memory sets the number of workers, segments are read ahead to learn if there are
    // fewer. One less than the workers is enough: if input is left, it holds the last one.
    // A worker only makes way for helpers when there is input left after one segment more than
    // the workers: up to there, all of them side by side are as fast or faster.
    let lends = options.tier == Tier::Turbo && options.level >= 5;
    let one_less = |max_mem: usize, slots: usize| {
        lends && helpers_beat_a_worker(options, max_mem, slots, worker_budget, seg_window)
    };
    let count_to = if one_less(options.max_mem_bytes, active_workers) {
        active_workers + 1
    } else if lends && options.max_mem_bytes / worker_budget.max(1) <= active_workers {
        active_workers - 1
    } else {
        0
    };

    // Buffer the leading segments (before anything is written) to decide on a shared
    // `pred_wrt` dictionary using raw transformed bytes (zero double coding).
    let mut lookahead = LookaheadPrepared {
        work: VecDeque::new(),
        dict: None,
    };
    let ahead = shared_dict_lookahead(options, seg_window);
    if ahead >= 2 {
        read_ahead(&mut queued, ahead, reader, &mut pending, &mut input_eof, seg_window)?;
        if queued.len() >= 2 {
            let raws: Vec<_> = queued.drain(..).collect();
            let more = count_to.saturating_sub(raws.len());
            let prepare = move || shared_dict_lookahead_prepare(raws, options, worker_budget, active_workers);
            lookahead = if more == 0 {
                prepare()?
            } else {
                // The transforms leave this thread idle. What it reads meanwhile, one window a
                // segment, takes the place of workers that have not started.
                std::thread::scope(|scope| {
                    let prepared = scope.spawn(prepare);
                    let read =
                        read_ahead(&mut queued, more, reader, &mut pending, &mut input_eof, seg_window);
                    let prepared = prepared.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    read.and(prepared)
                })?
            };
        }
    }
    let LookaheadPrepared {
        work: mut ahead_work,
        dict: ahead_dict,
    } = lookahead;
    let (dict, dict_record) = match ahead_dict {
        Some((d, record)) => (Some(d), record),
        None => (None, Vec::new()),
    };
    if let Some(d) = &dict {
        // The dictionary stays in memory next to the workers.
        let avail = options.max_mem_bytes.saturating_sub(d.heap_bytes());
        let mem_slots = if cfg!(feature = "cb") && options.tier == Tier::Balanced {
            cb_encode_workers_mem(options, worker_budget, avail)
        } else {
            (avail / worker_budget.max(1)).max(1)
        };
        active_workers = active_workers.min(mem_slots);
    }
    let dict = dict.as_ref();
    let dict_heap = dict.map_or(0, SharedPwDict::heap_bytes);
    let max_mem = options.max_mem_bytes.saturating_sub(dict_heap);

    let mut slots = active_workers;
    let buffered = ahead_work.len() + queued.len();
    if lends && input_eof && pending.is_empty() {
        // Every segment is in memory: a slot without one is free for the helpers.
        active_workers = slots.min(buffered.max(1));
    } else if buffered > slots && one_less(max_mem, slots) {
        slots -= 1;
        active_workers = slots;
    }
    let max_in_flight = if active_workers <= 1 {
        1
    } else {
        active_workers.saturating_add(1)
    };

    struct SlackReset<'a>(&'a SpareThreads);
    impl Drop for SlackReset<'_> {
        fn drop(&mut self) {
            self.0.set_mem_slack(0);
        }
    }
    let helper_mem = if lends {
        HelperMemory::of_turbo(
            max_mem,
            active_workers,
            slots,
            worker_budget,
            seg_window,
            buffered.saturating_sub(slots).max(1) + 1,
        )
    } else if cfg!(feature = "cc") && options.tier == Tier::High && options.level >= 3 {
        #[cfg(feature = "cc")]
        {
            let sched = high_encode_schedule(
                active_workers,
                options.max_mem_bytes,
                worker_budget,
                options.level,
                seg_window,
            );
            let slack = sched
                .footprint
                .total(active_workers)
                .map_or(0, |used| options.max_mem_bytes.saturating_sub(used.saturating_add(dict_heap)));
            HelperMemory { slack, per_worker: 0 }
        }
        #[cfg(not(feature = "cc"))]
        {
            HelperMemory::default()
        }
    } else {
        HelperMemory::default()
    };
    let _slack_guard = SlackReset(spare);
    // Setting the slack is only safe before the first helper starts. So what the workers will
    // free is set too, held here, and given back as they run out of segments.
    spare.set_mem_slack(
        helper_mem
            .slack
            .saturating_add(active_workers.saturating_mul(helper_mem.per_worker)),
    );
    let mut held: Vec<_> = (0..active_workers)
        .map(|_| spare.try_take_mem(helper_mem.per_worker))
        .collect();

    let mut header_flags = if options.write_index {
        ARCHIVE_FLAG_HAS_INDEX
    } else {
        0
    };
    if dict.is_some() {
        header_flags |= ARCHIVE_FLAG_SHARED_DICT;
    }
    let archive_header = ArchiveHeader {
        version: CONTAINER_VERSION,
        flags: header_flags,
        max_mem_bytes: options.max_mem_bytes as u64,
        default_seg_bytes: seg_window as u32,
        total_orig_bytes_hint: None,
    };
    write_archive_header(writer, &archive_header)?;

    let mut tracker = StreamWriteTracker::new();
    if dict.is_some() {
        writer.write_all(&dict_record)?;
        tracker.archive_pos += dict_record.len() as u64;
    }
    drop(dict_record);

    if active_workers <= 1 {
        while let Some(work) = next_work(
            &mut ahead_work,
            &mut queued,
            reader,
            &mut pending,
            &mut input_eof,
            seg_window,
        )? {
            let encoded = run_segment_work(work, options, worker_budget, spare, dict, None)?;
            tracker.emit_segment(writer, encoded)?;
        }
    } else {
        struct EncodeJob {
            seq: usize,
            work: SegmentWork,
        }
        struct EncodePipe {
            in_queue: VecDeque<EncodeJob>,
            ready: BTreeMap<usize, EncodedSegment>,
            eof: bool,
            err: Option<Error>,
        }

        let pipe = Mutex::new(EncodePipe {
            in_queue: VecDeque::with_capacity(max_in_flight),
            ready: BTreeMap::new(),
            eof: false,
            err: None,
        });
        let cv_work = Condvar::new();
        let cv_main = Condvar::new();

        std::thread::scope(|scope| {
            for _ in 0..active_workers {
                scope.spawn(|| loop {
                    let job = {
                        let mut st = lock_unpoison(&pipe);
                        loop {
                            if st.err.is_some() {
                                return;
                            }
                            if let Some(j) = st.in_queue.pop_front() {
                                break Some(j);
                            }
                            if st.eof {
                                break None;
                            }
                            st = wait_unpoison(&cv_work, st);
                        }
                    };
                    let Some(job) = job else { break };
                    match run_segment_work(job.work, options, worker_budget, spare, dict, high_gate.as_ref()) {
                        Ok(encoded) => {
                            let mut st = lock_unpoison(&pipe);
                            if st.err.is_some() {
                                return;
                            }
                            st.ready.insert(job.seq, encoded);
                            cv_main.notify_one();
                        }
                        Err(e) => {
                            let mut st = lock_unpoison(&pipe);
                            if st.err.is_none() {
                                st.err = Some(e);
                            }
                            st.eof = true;
                            cv_work.notify_all();
                            cv_main.notify_all();
                            return;
                        }
                    }
                });
            }

            let mut next_submit = 0usize;
            let mut next_write = 0usize;
            let mut reader_finished = false;

            loop {
                // Drain all consecutive ready segments strictly in submission order.
                let mut aborted = false;
                loop {
                    let ready_seg = {
                        let mut st = lock_unpoison(&pipe);
                        if st.err.is_some() {
                            aborted = true;
                            break;
                        }
                        if input_eof && pending.is_empty() && ahead_work.is_empty() && queued.is_empty() {
                            // The input is over: no more workers are needed than segments are left to code.
                            held.truncate(next_submit - next_write - st.ready.len());
                        }
                        st.ready.remove(&next_write)
                    };
                    let Some(seg) = ready_seg else { break };
                    if let Err(e) = tracker.emit_segment(writer, seg) {
                        let mut st = lock_unpoison(&pipe);
                        if st.err.is_none() {
                            st.err = Some(e);
                        }
                        st.eof = true;
                        cv_work.notify_all();
                        cv_main.notify_all();
                        return;
                    }
                    next_write += 1;
                }
                if aborted {
                    break;
                }

                let in_flight = next_submit - next_write;
                if !reader_finished && in_flight < max_in_flight {
                    match next_work(
                        &mut ahead_work,
                        &mut queued,
                        reader,
                        &mut pending,
                        &mut input_eof,
                        seg_window,
                    ) {
                        Ok(Some(work)) => {
                            let mut st = lock_unpoison(&pipe);
                            if st.err.is_some() {
                                break;
                            }
                            st.in_queue.push_back(EncodeJob {
                                seq: next_submit,
                                work,
                            });
                            next_submit += 1;
                            cv_work.notify_one();
                            continue;
                        }
                        Ok(None) => {
                            reader_finished = true;
                            let mut st = lock_unpoison(&pipe);
                            st.eof = true;
                            cv_work.notify_all();
                            continue;
                        }
                        Err(e) => {
                            let mut st = lock_unpoison(&pipe);
                            if st.err.is_none() {
                                st.err = Some(e);
                            }
                            st.eof = true;
                            cv_work.notify_all();
                            cv_main.notify_all();
                            break;
                        }
                    }
                }

                if reader_finished && next_write == next_submit {
                    break;
                }

                // Wait without spinning until a segment is ready or an error occurs, then go round.
                let st = lock_unpoison(&pipe);
                if st.err.is_none() && !st.ready.contains_key(&next_write) {
                    drop(wait_unpoison(&cv_main, st));
                }
            }
        });

        let st = pipe.into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(err) = st.err {
            return Err(err);
        }
    }

    let segment_count = u32::try_from(tracker.segments.len())
        .map_err(|_| Error::InvalidInput("archive segment count exceeds u32::MAX".into()))?;
    let trailer = EndTrailer {
        total_orig_bytes: tracker.orig_offset,
        segment_count,
        global_crc32: tracker.global_crc32,
    };
    let trailer_bytes = write_end_trailer(writer, &trailer)?;
    let index_offset = tracker
        .archive_pos
        .checked_add(trailer_bytes)
        .ok_or_else(|| Error::InvalidInput("archive byte offset overflow".into()))?;

    let total_comp_bytes = if options.write_index {
        let index_bytes_len = footer_index_encoded_len(tracker.segments.len())?;
        let final_len = index_offset
            .checked_add(index_bytes_len)
            .ok_or_else(|| Error::InvalidInput("archive byte length overflow".into()))?;
        let footer = FooterIndex {
            total_orig_bytes: tracker.orig_offset,
            total_comp_bytes: final_len,
            global_crc32: tracker.global_crc32,
            segments: tracker.segments.clone(),
        };
        let encoded_index = encode_footer_index(&footer, index_offset)?;
        writer.write_all(&encoded_index)?;
        final_len
    } else {
        index_offset
    };

    writer.flush()?;

    Ok(ArchiveInfo {
        version: archive_header.version,
        flags: archive_header.flags,
        max_mem_bytes: archive_header.max_mem_bytes,
        default_seg_bytes: archive_header.default_seg_bytes,
        total_orig_bytes: tracker.orig_offset,
        total_comp_bytes,
        global_crc32: tracker.global_crc32,
        has_index: options.write_index,
        segments: tracker.segments,
    })
}

fn is_cm_tier(tier: Tier) -> bool {
    matches!(tier, Tier::UltraCm | Tier::Extreme | Tier::Hutter1T)
}

fn decode_budget_for_segment(
    seg_hdr: &SegmentHeader,
    archive_hdr: &ArchiveHeader,
    decode_max_mem: usize,
) -> Result<usize> {
    let enc_max_mem = usize::try_from(archive_hdr.max_mem_bytes)
        .unwrap_or(usize::MAX)
        .max(MIN_MAX_MEM_BYTES);
    let enc_worker = worker_budget_for_tier(
        seg_hdr.tier,
        i32::from(seg_hdr.level),
        enc_max_mem,
        archive_hdr.default_seg_bytes as usize,
    );
    // Turbo decoding needs the payload, the output and the buffers of one block, far less
    // than the encoder's tables. The need is the same for every segment of an archive, so
    // the worker count chosen from the first one holds for the others.
    #[cfg(feature = "cl")]
    if seg_hdr.tier == Tier::Turbo {
        let need = uz_models::cl::decode_worker_bytes(
            archive_hdr.default_seg_bytes as usize,
            seg_hdr.transformed_len as usize,
        );
        return Ok(need.min(decode_max_mem));
    }
    if is_cm_tier(seg_hdr.tier) {
        if enc_worker > decode_max_mem {
            return Err(Error::InvalidInput(format!(
                "segment requires {enc_worker} bytes which exceeds the {decode_max_mem}-byte memory ceiling"
            )));
        }
        Ok(enc_worker)
    } else {
        Ok(enc_worker.min(decode_max_mem))
    }
}

/// Reads, decodes and checks the shared dictionary record that must follow the archive header
/// of an archive flagged [`ARCHIVE_FLAG_SHARED_DICT`]. Returns the dictionary and the record
/// length.
fn read_shared_dict<R: Read>(reader: &mut R, max_mem_bytes: usize) -> Result<(SharedPwDict, u64)> {
    let mut tag = [0u8; 1];
    read_exact_checked(reader, &mut tag, "shared dictionary record tag")?;
    if tag[0] != RECORD_SHARED_DICT {
        return Err(Error::CorruptStream(
            "archive flags a shared dictionary but its record is missing".into(),
        ));
    }
    let hdr = read_shared_dict_header(reader)?;
    let raw_len = hdr.raw_len as usize;
    let stored_len = hdr.stored_len as usize;
    if raw_len.saturating_add(stored_len) > max_mem_bytes {
        return Err(Error::InvalidInput(
            "shared dictionary exceeds decoder memory ceiling".into(),
        ));
    }
    let mut stored = try_alloc_vec(stored_len, "shared dictionary")?;
    read_exact_checked(reader, &mut stored, "shared dictionary")?;
    let raw = if (hdr.dict_flags & SHARED_DICT_FLAG_RAW) != 0 {
        stored
    } else {
        ensure_tier_enabled(hdr.codec_tier)?;
        let desc = shared_dict_descriptor();
        let plan = MemoryPlan::compute(max_mem_bytes, raw_len, desc.kind, hdr.codec_tier);
        decode_tier_payload(&stored, &desc, &plan, i32::from(hdr.codec_level), &SpareThreads::new(0))?
    };
    if raw.len() != raw_len {
        return Err(Error::CorruptStream(
            "decoded shared dictionary length mismatch".into(),
        ));
    }
    if crc32(&raw) != hdr.raw_crc32 {
        return Err(Error::CorruptStream("shared dictionary CRC-32 mismatch".into()));
    }
    let dict = SharedPwDict::from_bytes(&raw)
        .ok_or_else(|| Error::CorruptStream("malformed shared pred_wrt dictionary".into()))?;
    Ok((dict, hdr.record_len()))
}

fn decode_one_segment(
    header: SegmentHeader,
    payload: Vec<u8>,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
) -> Result<Vec<u8>> {
    let _busy = spare.enter();
    let dict = if (header.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
        Some(dict.ok_or_else(|| {
            Error::CorruptStream("segment uses a shared dictionary the archive does not have".into())
        })?)
    } else {
        None
    };
    let decoded = if (header.flags & SEG_FLAG_BYPASS_STORE) != 0 {
        payload
    } else {
        ensure_tier_enabled(header.tier)?;
        let plan = MemoryPlan::compute(
            worker_budget,
            header.transformed_len as usize,
            header.desc.kind,
            header.tier,
        );
        let transformed = decode_tier_payload(
            &payload,
            &header.desc,
            &plan,
            i32::from(header.level),
            spare,
        )?;
        if transformed.len() != header.transformed_len as usize {
            return Err(Error::CorruptStream(
                "decoded transformed segment length mismatch".into(),
            ));
        }
        uz_transforms::undo_owned_shared(transformed, &header.desc, dict)?
    };

    if decoded.len() != header.orig_len as usize {
        return Err(Error::CorruptStream(
            "decoded segment length does not match header orig_len".into(),
        ));
    }
    if crc32(&decoded) != header.orig_crc32 {
        return Err(Error::CorruptStream("segment CRC-32 mismatch".into()));
    }
    Ok(decoded)
}

enum NextRecord {
    Segment {
        comp_offset: u64,
        record_bytes: u64,
        header: SegmentHeader,
        payload: Vec<u8>,
    },
    End(EndTrailer),
}

fn read_next_record<R: Read>(
    reader: &mut R,
    archive_pos: u64,
    max_mem_bytes: usize,
    has_dict: bool,
) -> Result<NextRecord> {
    let mut tag = [0u8; 1];
    read_exact_checked(reader, &mut tag, "archive record tag")?;
    match tag[0] {
        RECORD_SEGMENT => {
            let (header, hdr_bytes) = read_segment_header(reader, max_mem_bytes)?;
            if (header.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 && !has_dict {
                return Err(Error::CorruptStream(
                    "segment uses a shared dictionary the archive does not have".into(),
                ));
            }
            let orig_len = header.orig_len as usize;
            let transformed_len = header.transformed_len as usize;
            let stored_len = header.stored_len as usize;
            if orig_len > MAX_SEGMENT_BYTES
                || transformed_len > MAX_SEGMENT_BYTES.saturating_add(1 << 20)
            {
                return Err(Error::CorruptStream(
                    "segment uncompressed length exceeds format limit".into(),
                ));
            }
            if orig_len > max_mem_bytes || stored_len > max_mem_bytes {
                return Err(Error::InvalidInput(
                    "segment size exceeds decoder memory ceiling".into(),
                ));
            }
            let mut payload = try_alloc_vec(stored_len, "segment payload")?;
            read_exact_checked(reader, &mut payload, "segment payload")?;
            let record_bytes = 1u64
                .checked_add(hdr_bytes)
                .and_then(|v| v.checked_add(u64::from(header.stored_len)))
                .ok_or_else(|| Error::CorruptStream("segment record size overflow".into()))?;
            Ok(NextRecord::Segment {
                comp_offset: archive_pos,
                record_bytes,
                header,
                payload,
            })
        }
        RECORD_END => {
            let trailer = read_end_trailer(reader)?;
            Ok(NextRecord::End(trailer))
        }
        other => Err(Error::CorruptStream(format!(
            "unexpected archive record tag 0x{other:02x}"
        ))),
    }
}

fn decompress_impl<R: Read, W: Write>(
    reader: &mut R,
    mut writer: Option<&mut W>,
    max_mem_bytes: usize,
    threads: usize,
    spare: &SpareThreads,
) -> Result<ArchiveInfo> {
    if max_mem_bytes < MIN_MAX_MEM_BYTES {
        return Err(Error::InvalidInput(format!(
            "decoder memory ceiling must be at least {MIN_MAX_MEM_BYTES} bytes (got {max_mem_bytes})"
        )));
    }

    let archive_header = read_archive_header(reader)?;
    let mut archive_pos = ARCHIVE_HEADER_LEN as u64;
    let shared_dict = if (archive_header.flags & ARCHIVE_FLAG_SHARED_DICT) != 0 {
        let (d, record_len) = read_shared_dict(reader, max_mem_bytes)?;
        archive_pos += record_len;
        Some(d)
    } else {
        None
    };
    let dict = shared_dict.as_ref();
    // The dictionary stays in memory next to the segment workers.
    let pool_mem = max_mem_bytes
        .saturating_sub(dict.map_or(0, SharedPwDict::heap_bytes))
        .max(MIN_MAX_MEM_BYTES);
    let mut orig_offset = 0u64;
    let mut global_crc32 = 0u32;
    let mut segments = Vec::new();

    // Peek the first record so empty archives spawn zero threads and homogeneous archives size
    // their worker pool to the actual segment tier/level.
    let first_record = read_next_record(reader, archive_pos, pool_mem, dict.is_some())?;
    let end_trailer = match first_record {
        NextRecord::End(trailer) => trailer,
        NextRecord::Segment {
            comp_offset,
            record_bytes,
            header,
            payload,
        } => {
            let first_needed = decode_budget_for_segment(&header, &archive_header, pool_mem)?;
            // A High archive sizes its workers from the profiles its header allows, so a stored
            // first segment cannot raise the count. Each segment then gets a slot only if its
            // recorded profile and lengths fit one; other segments decode alone.
            let high = high_decode_schedule(&header, &payload, &archive_header, pool_mem, threads);
            let cb = if high.is_none() {
                cb_decode_schedule(&header, &payload, &archive_header, pool_mem, threads)
            } else {
                None
            };
            let active_workers = if let Some(h) = &high {
                h.workers
            } else if let Some(c) = &cb {
                c.workers
            } else if header.tier == Tier::Hutter1T
                || header.tier == Tier::High && cfg!(feature = "cc")
                || header.tier == Tier::Balanced && cfg!(feature = "cb")
                || !cfg!(feature = "multi-thread")
            {
                // A High/Balanced first segment too large for a slot: everything decodes in turn.
                1
            } else {
                let mem_slots = (pool_mem / first_needed.max(1)).max(1);
                clamp_workers(threads).min(mem_slots)
            };

            let mut record_summary = |comp_offset: u64,
                                      orig_len: u32,
                                      stored_len: u32,
                                      tier: Tier,
                                      kind: uz_kernels::StreamKind,
                                      flags: u8,
                                      orig_crc32: u32,
                                      raw: &[u8]|
             -> Result<()> {
                if let Some(w) = writer.as_deref_mut() {
                    w.write_all(raw)?;
                }
                segments.push(SegmentSummary {
                    orig_offset,
                    comp_offset,
                    orig_len,
                    stored_len,
                    tier,
                    kind,
                    flags,
                });
                orig_offset = orig_offset
                    .checked_add(u64::from(orig_len))
                    .ok_or_else(|| Error::CorruptStream("total original size overflow".into()))?;
                global_crc32 = crc32_combine(global_crc32, orig_crc32, u64::from(orig_len));
                Ok(())
            };

            if active_workers <= 1 {
                let (orig_len, stored_len, tier, kind, flags, orig_crc32) = (
                    header.orig_len,
                    header.stored_len,
                    header.tier,
                    header.desc.kind,
                    header.flags,
                    header.orig_crc32,
                );
                let first_budget = if is_cm_tier(tier) {
                    first_needed
                } else {
                    pool_mem
                };
                let decoded = decode_one_segment(header, payload, first_budget, spare, dict)?;
                record_summary(
                    comp_offset,
                    orig_len,
                    stored_len,
                    tier,
                    kind,
                    flags,
                    orig_crc32,
                    &decoded,
                )?;
                archive_pos = archive_pos
                    .checked_add(record_bytes)
                    .ok_or_else(|| Error::CorruptStream("archive offset overflow".into()))?;

                loop {
                    match read_next_record(reader, archive_pos, pool_mem, dict.is_some())? {
                        NextRecord::End(trailer) => break trailer,
                        NextRecord::Segment {
                            comp_offset,
                            record_bytes,
                            header,
                            payload,
                        } => {
                            let needed =
                                decode_budget_for_segment(&header, &archive_header, pool_mem)?;
                            let (orig_len, stored_len, tier, kind, flags, orig_crc32) = (
                                header.orig_len,
                                header.stored_len,
                                header.tier,
                                header.desc.kind,
                                header.flags,
                                header.orig_crc32,
                            );
                            let budget = if is_cm_tier(tier) {
                                needed
                            } else {
                                pool_mem
                            };
                            let decoded = decode_one_segment(header, payload, budget, spare, dict)?;
                            record_summary(
                                comp_offset,
                                orig_len,
                                stored_len,
                                tier,
                                kind,
                                flags,
                                orig_crc32,
                                &decoded,
                            )?;
                            archive_pos = archive_pos
                                .checked_add(record_bytes)
                                .ok_or_else(|| {
                                    Error::CorruptStream("archive offset overflow".into())
                                })?;
                        }
                    }
                }
            } else {
                let worker_budget = pool_mem / active_workers;
                let max_in_flight = active_workers.saturating_add(1);

                struct DecodeJob {
                    seq: usize,
                    header: SegmentHeader,
                    payload: Vec<u8>,
                    budget: usize,
                }
                struct ReadyDecoded {
                    raw: Vec<u8>,
                }
                struct PendingMeta {
                    comp_offset: u64,
                    orig_len: u32,
                    stored_len: u32,
                    orig_crc32: u32,
                    tier: Tier,
                    kind: uz_kernels::StreamKind,
                    flags: u8,
                }
                struct DecodePipe {
                    in_queue: VecDeque<DecodeJob>,
                    ready: BTreeMap<usize, ReadyDecoded>,
                    eof: bool,
                    err: Option<Error>,
                }

                let pipe = Mutex::new(DecodePipe {
                    in_queue: VecDeque::with_capacity(max_in_flight),
                    ready: BTreeMap::new(),
                    eof: false,
                    err: None,
                });
                let cv_work = Condvar::new();
                let cv_main = Condvar::new();
                let mut found_trailer: Option<EndTrailer> = None;

                std::thread::scope(|scope| {
                    for _ in 0..active_workers {
                        scope.spawn(|| loop {
                            let job = {
                                let mut st = lock_unpoison(&pipe);
                                loop {
                                    if st.err.is_some() {
                                        return;
                                    }
                                    if let Some(j) = st.in_queue.pop_front() {
                                        break Some(j);
                                    }
                                    if st.eof {
                                        break None;
                                    }
                                    st = wait_unpoison(&cv_work, st);
                                }
                            };
                            let Some(job) = job else { break };
                            match decode_one_segment(job.header, job.payload, job.budget, spare, dict) {
                                Ok(raw) => {
                                    let mut st = lock_unpoison(&pipe);
                                    if st.err.is_some() {
                                        return;
                                    }
                                    st.ready.insert(job.seq, ReadyDecoded { raw });
                                    cv_main.notify_one();
                                }
                                Err(e) => {
                                    let mut st = lock_unpoison(&pipe);
                                    if st.err.is_none() {
                                        st.err = Some(e);
                                    }
                                    st.eof = true;
                                    cv_work.notify_all();
                                    cv_main.notify_all();
                                    return;
                                }
                            }
                        });
                    }

                    let mut meta_queue: VecDeque<(usize, PendingMeta)> = VecDeque::new();
                    let mut next_submit = 1usize;
                    let mut next_write = 0usize;
                    let mut reader_done = false;

                    // Seed segment 0 from the peeked record.
                    let first_budget = if high.is_some() || cb.is_some() {
                        // High/Balanced plans admit profiles as the sequential path does; the slot
                        // count, not the plan, keeps the total within the ceiling.
                        pool_mem
                    } else if is_cm_tier(header.tier) {
                        first_needed
                    } else {
                        worker_budget
                    };
                    meta_queue.push_back((
                        0,
                        PendingMeta {
                            comp_offset,
                            orig_len: header.orig_len,
                            stored_len: header.stored_len,
                            orig_crc32: header.orig_crc32,
                            tier: header.tier,
                            kind: header.desc.kind,
                            flags: header.flags,
                        },
                    ));
                    archive_pos = match archive_pos.checked_add(record_bytes) {
                        Some(p) => p,
                        None => {
                            let mut st = lock_unpoison(&pipe);
                            st.err = Some(Error::CorruptStream("archive offset overflow".into()));
                            st.eof = true;
                            cv_work.notify_all();
                            return;
                        }
                    };
                    {
                        let mut st = lock_unpoison(&pipe);
                        st.in_queue.push_back(DecodeJob {
                            seq: 0,
                            header,
                            payload,
                            budget: first_budget,
                        });
                        cv_work.notify_one();
                    }

                    let fail_pipe = |pipe: &Mutex<DecodePipe>,
                                     cv_work: &Condvar,
                                     cv_main: &Condvar,
                                     e: Error| {
                        let mut st = lock_unpoison(pipe);
                        if st.err.is_none() {
                            st.err = Some(e);
                        }
                        st.eof = true;
                        cv_work.notify_all();
                        cv_main.notify_all();
                    };

                    loop {
                        // Drain ready decoded segments strictly in order.
                        let mut aborted = false;
                        loop {
                            let ready_item = {
                                let mut st = lock_unpoison(&pipe);
                                if st.err.is_some() {
                                    aborted = true;
                                    break;
                                }
                                st.ready.remove(&next_write)
                            };
                            let Some(done) = ready_item else { break };
                            let Some((seq, meta)) = meta_queue.pop_front() else {
                                fail_pipe(
                                    &pipe,
                                    &cv_work,
                                    &cv_main,
                                    Error::CorruptStream("internal decoder sequence mismatch".into()),
                                );
                                return;
                            };
                            debug_assert_eq!(seq, next_write);
                            if let Err(e) = record_summary(
                                meta.comp_offset,
                                meta.orig_len,
                                meta.stored_len,
                                meta.tier,
                                meta.kind,
                                meta.flags,
                                meta.orig_crc32,
                                &done.raw,
                            ) {
                                fail_pipe(&pipe, &cv_work, &cv_main, e);
                                return;
                            }
                            next_write += 1;
                        }
                        if aborted {
                            break;
                        }

                        let in_flight = next_submit - next_write;
                        if !reader_done && in_flight < max_in_flight {
                            match read_next_record(reader, archive_pos, pool_mem, dict.is_some()) {
                                Ok(NextRecord::End(trailer)) => {
                                    found_trailer = Some(trailer);
                                    reader_done = true;
                                    let mut st = lock_unpoison(&pipe);
                                    st.eof = true;
                                    cv_work.notify_all();
                                    continue;
                                }
                                Ok(NextRecord::Segment {
                                    comp_offset,
                                    record_bytes,
                                    header,
                                    payload,
                                }) => {
                                    let needed = match decode_budget_for_segment(
                                        &header,
                                        &archive_header,
                                        pool_mem,
                                    ) {
                                        Ok(b) => b,
                                        Err(e) => {
                                            fail_pipe(&pipe, &cv_work, &cv_main, e);
                                            return;
                                        }
                                    };
                                    archive_pos = match archive_pos.checked_add(record_bytes) {
                                        Some(p) => p,
                                        None => {
                                            fail_pipe(
                                                &pipe,
                                                &cv_work,
                                                &cv_main,
                                                Error::CorruptStream("archive offset overflow".into()),
                                            );
                                            return;
                                        }
                                    };

                                    let heavy = match (&high, &cb) {
                                        (Some(h), _) => !h.fits(&header, &payload),
                                        (_, Some(c)) => !c.fits(&header, &payload),
                                        (None, None) => needed > worker_budget,
                                    };
                                    if heavy {
                                        // Heavy segment in a mixed-tier archive: drain in-flight
                                        // workers first so total RAM stays <= the memory ceiling,
                                        // then decode inline with the full memory ceiling.
                                        while next_write < next_submit {
                                            let ready_item = {
                                                let mut st = lock_unpoison(&pipe);
                                                while st.err.is_none()
                                                    && !st.ready.contains_key(&next_write)
                                                {
                                                    st = wait_unpoison(&cv_main, st);
                                                }
                                                if st.err.is_some() {
                                                    return;
                                                }
                                                st.ready.remove(&next_write)
                                            };
                                            if let Some(done) = ready_item {
                                                let Some((_, meta)) = meta_queue.pop_front() else {
                                                    fail_pipe(
                                                        &pipe,
                                                        &cv_work,
                                                        &cv_main,
                                                        Error::CorruptStream(
                                                            "internal decoder sequence mismatch"
                                                                .into(),
                                                        ),
                                                    );
                                                    return;
                                                };
                                                if let Err(e) = record_summary(
                                                    meta.comp_offset,
                                                    meta.orig_len,
                                                    meta.stored_len,
                                                    meta.tier,
                                                    meta.kind,
                                                    meta.flags,
                                                    meta.orig_crc32,
                                                    &done.raw,
                                                ) {
                                                    fail_pipe(&pipe, &cv_work, &cv_main, e);
                                                    return;
                                                }
                                                next_write += 1;
                                            }
                                        }
                                        let (orig_len, stored_len, tier, kind, flags, seg_crc) = (
                                            header.orig_len,
                                            header.stored_len,
                                            header.tier,
                                            header.desc.kind,
                                            header.flags,
                                            header.orig_crc32,
                                        );
                                        let inline_budget = if is_cm_tier(tier) {
                                            needed
                                        } else {
                                            pool_mem
                                        };
                                        match decode_one_segment(header, payload, inline_budget, spare, dict) {
                                            Ok(decoded) => {
                                                if let Err(e) = record_summary(
                                                    comp_offset,
                                                    orig_len,
                                                    stored_len,
                                                    tier,
                                                    kind,
                                                    flags,
                                                    seg_crc,
                                                    &decoded,
                                                ) {
                                                    fail_pipe(&pipe, &cv_work, &cv_main, e);
                                                    return;
                                                }
                                            }
                                            Err(e) => {
                                                fail_pipe(&pipe, &cv_work, &cv_main, e);
                                                return;
                                            }
                                        }
                                        continue;
                                    }

                                    let seg_budget = if high.is_some() || cb.is_some() {
                                        pool_mem
                                    } else if is_cm_tier(header.tier) {
                                        needed
                                    } else {
                                        worker_budget
                                    };
                                    meta_queue.push_back((
                                        next_submit,
                                        PendingMeta {
                                            comp_offset,
                                            orig_len: header.orig_len,
                                            stored_len: header.stored_len,
                                            orig_crc32: header.orig_crc32,
                                            tier: header.tier,
                                            kind: header.desc.kind,
                                            flags: header.flags,
                                        },
                                    ));
                                    let mut st = lock_unpoison(&pipe);
                                    if st.err.is_some() {
                                        break;
                                    }
                                    st.in_queue.push_back(DecodeJob {
                                        seq: next_submit,
                                        header,
                                        payload,
                                        budget: seg_budget,
                                    });
                                    next_submit += 1;
                                    cv_work.notify_one();
                                    continue;
                                }
                                Err(e) => {
                                    fail_pipe(&pipe, &cv_work, &cv_main, e);
                                    break;
                                }
                            }
                        }

                        if reader_done && next_write == next_submit {
                            break;
                        }

                        let mut st = lock_unpoison(&pipe);
                        while st.err.is_none() && !st.ready.contains_key(&next_write) {
                            st = wait_unpoison(&cv_main, st);
                        }
                        if st.err.is_some() {
                            break;
                        }
                    }
                });

                let st = pipe.into_inner().unwrap_or_else(PoisonError::into_inner);
                if let Some(err) = st.err {
                    return Err(err);
                }
                found_trailer.ok_or_else(|| {
                    Error::CorruptStream("missing end-of-stream marker in UZv2 archive".into())
                })?
            }
        }
    };

    if end_trailer.total_orig_bytes != orig_offset {
        return Err(Error::CorruptStream(
            "archive trailer total_orig_bytes mismatch".into(),
        ));
    }
    if end_trailer.segment_count as usize != segments.len() {
        return Err(Error::CorruptStream(
            "archive trailer segment_count mismatch".into(),
        ));
    }
    if end_trailer.global_crc32 != global_crc32 {
        return Err(Error::CorruptStream(
            "archive global CRC-32 mismatch".into(),
        ));
    }

    let mut total_comp_bytes = archive_pos
        .checked_add(1 + END_TRAILER_LEN as u64)
        .ok_or_else(|| Error::CorruptStream("archive byte size overflow".into()))?;
    let has_index = (archive_header.flags & ARCHIVE_FLAG_HAS_INDEX) != 0;

    if has_index {
        let (footer, index_bytes) = read_footer_index_stream(reader, total_comp_bytes)?;
        total_comp_bytes = total_comp_bytes
            .checked_add(index_bytes)
            .ok_or_else(|| Error::CorruptStream("archive byte size overflow".into()))?;
        if footer.total_orig_bytes != orig_offset
            || footer.total_comp_bytes != total_comp_bytes
            || footer.global_crc32 != global_crc32
            || footer.segments != segments
        {
            return Err(Error::CorruptStream(
                "UZ2I footer index does not match decoded segment stream".into(),
            ));
        }
    }

    if let Some(w) = writer {
        w.flush()?;
    }

    Ok(ArchiveInfo {
        version: archive_header.version,
        flags: archive_header.flags,
        max_mem_bytes: archive_header.max_mem_bytes,
        default_seg_bytes: archive_header.default_seg_bytes,
        total_orig_bytes: orig_offset,
        total_comp_bytes,
        global_crc32,
        has_index,
        segments,
    })
}

/// Streams and decompresses a `UZv2` archive from `reader` into `writer`, checking per-segment
/// and global CRC-32 integrity while respecting `max_mem_bytes`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for an invalid memory ceiling or segment exceeding it,
/// [`Error::CorruptStream`] on truncation/CRC/format errors, [`Error::Unsupported`] for disabled
/// tiers or unknown format versions, or [`Error::Io`] on stream failure.
pub fn decompress_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    max_mem_bytes: usize,
    threads: usize,
) -> Result<ArchiveInfo> {
    let spare = SpareThreads::new(clamp_workers(threads));
    decompress_impl(reader, Some(writer), max_mem_bytes, threads, &spare)
}

/// Fully decodes and verifies per-segment and global CRC-32 checksums of a `UZv2` stream without
/// writing output bytes to disk.
///
/// # Errors
///
/// Same error conditions as [`decompress_stream`].
pub fn verify_stream<R: Read>(
    reader: &mut R,
    max_mem_bytes: usize,
    threads: usize,
) -> Result<ArchiveInfo> {
    let spare = SpareThreads::new(clamp_workers(threads));
    decompress_impl::<R, io::Sink>(reader, None, max_mem_bytes, threads, &spare)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::format::{DEFAULT_SEGMENT_BYTES, SHARED_DICT_HEADER_LEN, inspect_archive};

    const MIB: usize = 1 << 20;

    fn sample_xml(pages: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(pages * 220);
        for i in 0..pages {
            out.extend_from_slice(
                format!(
                    "  <page>\n    <title>Article {i}</title>\n    <text>UltraZip v2 segmented container verification text for document {i} with repeated English words and markup tags.</text>\n  </page>\n"
                )
                .as_bytes(),
            );
        }
        out
    }

    fn pseudo_random(len: usize, mut seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((seed >> 56) as u8);
        }
        out
    }

    #[cfg(all(feature = "cb", feature = "multi-thread"))]
    #[test]
    fn a_lone_balanced_segment_uses_the_threads_without_a_segment() {
        // 2.5 MiB that LZP cannot shorten: one segment, two entropy bands.
        let data: Vec<u8> = pseudo_random(5 * MIB / 2, 7).iter().map(|b| b'a' + b % 16).collect();
        let options = |threads| ArchiveOptions {
            tier: Tier::Balanced,
            level: 9,
            max_mem_bytes: 900 * MIB,
            segment_bytes: 4 * MIB,
            threads,
            ..ArchiveOptions::default()
        };
        // Memory allows as many segment workers as threads, for a single segment.
        assert_eq!(encode_schedule(&options(4)).0, 4);

        let run = |threads: usize| {
            let (enc, dec) = (SpareThreads::new(threads), SpareThreads::new(threads));
            let (mut archive, mut out) = (Vec::new(), Vec::new());
            let info = compress_with(&mut &data[..], &mut archive, &options(threads), &enc).unwrap();
            assert_eq!(info.segments.len(), 1);
            decompress_impl(&mut &archive[..], Some(&mut out), 900 * MIB, threads, &dec).unwrap();
            assert!(out == data);
            (archive, enc.helpers_started(), dec.helpers_started())
        };
        let (one, enc, dec) = run(1);
        assert_eq!((enc, dec), (0, 0), "nobody to help at one thread");
        let (four, enc, dec) = run(4);
        assert!(one == four, "the bytes depend on the threads");
        assert_eq!(enc, 1, "the second band waited for the first when compressing");
        assert!(dec >= 1, "the second band waited for the first when extracting");
    }

    /// The memory `spare` would give one helper now, to the byte.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    fn free_slack(spare: &SpareThreads) -> usize {
        // From the highest bit down, each power of two is taken at most once.
        let bits = (0..usize::BITS - 1).rev().map(|bit| 1usize << bit);
        let slots: Vec<_> = bits.filter_map(|n| Some((spare.try_take_mem(n)?, n))).collect();
        slots.iter().map(|(_, n)| n).sum()
    }

    /// Archive sink that notes, at each write, the archive offset and the memory free for helpers.
    /// The first write is the archive header, before any segment is coded.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    struct SlackProbe<'a> {
        spare: &'a SpareThreads,
        out: Vec<u8>,
        free: Vec<(usize, usize)>,
    }

    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    impl Write for SlackProbe<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.free.push((self.out.len(), free_slack(self.spare)));
            self.out.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Compresses `data`, checks that the archive is the one of a single thread and restores the
    /// data, and returns the memory that was free for helpers at each write.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    fn helper_memory(data: &[u8], opts: &ArchiveOptions) -> (Vec<(usize, usize)>, ArchiveInfo) {
        let spare = SpareThreads::new(clamp_workers(opts.threads));
        let mut sink = SlackProbe { spare: &spare, out: Vec::new(), free: Vec::new() };
        let info = compress_with(&mut &data[..], &mut sink, opts, &spare).unwrap();
        assert_eq!(free_slack(&spare), 0, "memory lent after the last segment");
        let one_thread = ArchiveOptions { threads: 1, ..opts.clone() };
        assert!(encode_bytes(data, &one_thread).0 == sink.out, "the bytes depend on the threads");
        let mut restored = Vec::new();
        decompress_stream(&mut &sink.out[..], &mut restored, opts.max_mem_bytes, 0).unwrap();
        assert!(restored == data);
        (sink.free, info)
    }

    /// Turbo options whose ceiling holds exactly `slots` workers and their pipeline: nothing is
    /// left for a helper while every slot has a segment. Also returns the budget of a worker.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    fn full_house_opts(level: i32, seg: usize, slots: usize) -> (ArchiveOptions, usize) {
        let budget = worker_budget_for_tier(Tier::Turbo, level, usize::MAX / 2, seg);
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level,
            max_mem_bytes: slots * budget + 2 * seg + 4 * MIB,
            segment_bytes: seg,
            threads: slots,
            ..ArchiveOptions::default()
        };
        assert_eq!(encode_schedule(&opts).0, slots);
        assert_eq!(encode_schedule(&opts).1, budget);
        (opts, budget)
    }

    /// 16 symbols in the high half: neither text nor high entropy, so every segment is cut at
    /// the window and goes through the codec.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    fn plain_binary(len: usize) -> Vec<u8> {
        pseudo_random(len, 5).iter().map(|b| 0x80 | (b & 0x0F)).collect()
    }

    /// Regression (exp cl-sched-turbo-slack): `--level 9 --mem 5000 --seg-mb 64` reserved nine
    /// worker budgets for a file of one segment, and its helper thread found no memory left.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    #[test]
    fn a_lone_turbo_segment_gets_the_memory_of_the_idle_slots() {
        // The level 9 helper of `uz_models::cl`: the match list and the index of a 2 MiB block.
        const HELPER: usize = 41 * MIB + 4;
        let reported = ArchiveOptions {
            tier: Tier::Turbo,
            level: 9,
            max_mem_bytes: 5000 * MIB,
            segment_bytes: 64 * MIB,
            threads: 0,
            ..ArchiveOptions::default()
        };
        // The same with two slots, for machines with fewer threads than the reported one.
        let (two_slots, _) = full_house_opts(9, 4 * MIB, clamp_workers(2));
        for opts in [reported, two_slots] {
            let (free, info) = helper_memory(&sample_xml(40), &opts);
            assert_eq!(info.segments.len(), 1);
            let (slots, budget, _) = encode_schedule(&opts);
            let slack = free[0].1;
            assert!(slots == 1 || slack >= HELPER, "{slots} slots, one segment: {slack} B for its helper");
            assert!(slack + budget <= opts.max_mem_bytes, "slack {slack} over the ceiling");
        }
    }

    /// Slots without a segment lend their memory from the start, however many there are; a full
    /// house lends nothing it does not have.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    #[test]
    fn turbo_slots_without_a_segment_lend_their_memory() {
        let (seg, slots) = (64 << 10, clamp_workers(8));
        let (opts, budget) = full_house_opts(5, seg, slots);
        for segments in 1..=slots + 1 {
            let (free, info) = helper_memory(&plain_binary(segments * seg), &opts);
            assert_eq!(info.segments.len(), segments);
            let slack = free[0].1;
            let at = format!("{segments} segments, {slots} slots: {slack} B lent");
            // A worker may hold its raw segment in a buffer twice its size.
            let idle = slots.saturating_sub(segments);
            assert!(slack >= (idle * budget).saturating_sub(segments * seg), "{at}");
            assert!(slack + segments.min(slots) * budget <= opts.max_mem_bytes, "{at}");
        }
    }

    /// Regression (exp cl-sched-turbo-slack): the workers without a segment at the end of the
    /// input lend their memory while the others code. Before, neither they nor the segments that
    /// wait for a worker do.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    #[test]
    fn turbo_workers_out_of_segments_lend_their_memory() {
        let slots = clamp_workers(2);
        if slots < 2 {
            return;
        }
        let seg = 256 << 10;
        let (house, budget) = full_house_opts(5, seg, slots);
        // The dictionary lookahead reads all four: two wait, one more than the pipeline holds.
        let opts = ArchiveOptions { max_mem_bytes: house.max_mem_bytes + seg, ..house };
        assert_eq!(shared_dict_lookahead(&opts, seg), 4);
        let (free, info) = helper_memory(&plain_binary(4 * seg), &opts);
        assert_eq!(info.segments.len(), 4);

        let offset = |segment: usize| info.segments[segment].comp_offset as usize;
        // When the last segment is written both workers are done, each with a payload at most.
        let last = free.iter().find(|(at, _)| *at == offset(3)).unwrap();
        assert_eq!(last.1, 2 * (budget - 2 * seg), "lent at the last segment");
        // It is only submitted once the first is written.
        let mut first = free.iter().filter(|(at, _)| *at < offset(1));
        assert!(first.all(|(_, free)| *free == 0), "lent with work left: {free:?}");
    }

    /// Regression (exp cl-mt-event-helper-pool): where the budgets of the workers took all of the
    /// memory, the threads without a segment idled until the last segments. One worker less pays
    /// for their help. None makes way where they code the whole input side by side, or all but
    /// its last segment, nor where every thread has a segment, nor where a segment is too short.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    #[test]
    fn one_turbo_worker_makes_room_for_the_helpers_of_the_others() {
        let threads = clamp_workers(0);
        for slots in [5, 9] {
            // The workers that are left, and four helpers.
            if threads < slots - 1 + 4 {
                continue;
            }
            let lent = |coded: usize, stored: usize, seg: usize, threads: usize| {
                let (house, budget) = full_house_opts(5, seg, slots);
                let mut data = plain_binary(coded * seg);
                // A line end would cut a segment before the window.
                data.extend(pseudo_random(stored * seg, 6).iter().map(|&b| if b == b'\n' { 0 } else { b }));
                let (free, info) = helper_memory(&data, &ArchiveOptions { threads, ..house });
                assert_eq!(info.segments.len(), coded + stored);
                (free[0].1, budget)
            };
            // Segments of four blocks. The budget of the worker is lent, less one more segment
            // that waits.
            let (free, budget) = lent(2, slots, MIB, 0);
            assert_eq!(free, budget - MIB, "{slots} slots, more segments");
            for segments in [slots, slots + 1] {
                assert_eq!(lent(0, segments, MIB, 0).0, 0, "{slots} slots, {segments} segments");
            }
            assert_eq!(lent(0, slots + 2, MIB, slots).0, 0, "{slots} slots, no idle thread");
            assert_eq!(lent(0, slots + 2, MIB / 2, 0).0, 0, "{slots} slots, segments of two blocks");
        }
    }

    /// Regression (exp cl-mt-event-helper-pool): the buffer of a raw segment doubled past the window
    /// for one byte, and what the helpers take did not account for the other half.
    #[test]
    fn raw_segments_have_no_room_beyond_the_window() {
        /// Reads `left` bytes, at most `step` at once.
        struct Steps {
            left: usize,
            step: usize,
        }
        impl Read for Steps {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = buf.len().min(self.step).min(self.left);
                buf[..n].fill(b'x');
                self.left -= n;
                Ok(n)
            }
        }
        for window in [1000, 64 << 10, 100_000, MIB, 5 * MIB / 2] {
            for step in [999, 64 << 10, usize::MAX] {
                let mut input = Steps { left: 3 * window + window / 3, step };
                let (mut pending, mut eof, mut lens) = (Vec::new(), false, Vec::new());
                while let Some((raw, _)) = read_next_segment(&mut input, &mut pending, &mut eof, window).unwrap() {
                    let room = raw.capacity().max(pending.capacity());
                    assert!(room <= window + 1, "{room} B for a window of {window} B, {step} B at once");
                    lens.push(raw.len());
                }
                assert_eq!(lens, [window, window, window, window / 3]);
            }
        }
    }

    /// What the running workers need, what waits outside them and what the helpers may take fit
    /// the ceiling together, however many workers are done. And a slot without a segment, or a
    /// worker that makes way for helpers, never leaves them less than a full house does.
    #[test]
    fn turbo_helper_memory_stays_under_the_ceiling() {
        for level in 5..=9 {
            for seg in [64 << 10, 256 << 10, MIB, 4 * MIB, 16 * MIB, 64 * MIB, 128 * MIB, 256 * MIB] {
                for max_mem in [64, 100, 256, 512, 900, 1500, 2048, 3000, 4096, 5000, 8000, 20_000].map(|m| m * MIB) {
                    let budget = worker_budget_for_tier(Tier::Turbo, level, max_mem, seg);
                    let seg = seg.min(max_segment_window_for_budget(budget));
                    let slots = (max_mem / budget).clamp(1, 16);
                    // A segment in some of the slots, or in every one there is.
                    let houses = (1..=slots).flat_map(|w| [(w, slots), (w, w)]);
                    for ((workers, slots), waiting) in houses.flat_map(|h| [(h, 2), (h, 3), (h, 5)]) {
                        let mem = HelperMemory::of_turbo(max_mem, workers, slots, budget, seg, waiting);
                        let at = format!("L{level} under {max_mem} B, {workers} of {slots} slots: {mem:?}");
                        let full_house = slots * budget + waiting * seg + 4 * MIB;
                        assert!(mem.slack >= max_mem.saturating_sub(full_house), "{at}");
                        let outside = if workers == slots { waiting * seg } else { 0 };
                        for done in 0..=workers {
                            // The last payload of a worker that is done: two windows at most.
                            let held = (workers - done) * budget + done * 2 * seg + outside + 4 * MIB;
                            let lent = mem.slack + done * mem.per_worker;
                            assert!(lent == 0 || lent + held <= max_mem, "{at}, {done} done");
                        }
                    }
                }
            }
        }
    }

    /// One worker less only where that pays for four more helpers, for which threads are idle.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    #[test]
    fn a_turbo_worker_makes_way_only_where_helpers_beat_it() {
        let beaten = |level, seg_mib, mem_mib, threads| {
            let opts = ArchiveOptions {
                tier: Tier::Turbo,
                level,
                max_mem_bytes: mem_mib * MIB,
                segment_bytes: seg_mib * MIB,
                threads,
                ..ArchiveOptions::default()
            };
            let (slots, budget, _) = encode_schedule(&opts);
            let seg = opts.segment_bytes.min(max_segment_window_for_budget(budget));
            (slots, helpers_beat_a_worker(&opts, opts.max_mem_bytes, slots, budget, seg))
        };
        if clamp_workers(16) == 16 {
            // The tar and enwik9 of the experiment: nine budgets fill the ceiling.
            assert_eq!(beaten(9, 64, 5000, 16), (9, true));
            assert_eq!(beaten(5, 4, 900, 16), (12, true));
            assert_eq!(beaten(9, 16, 2048, 16), (5, false), "five helpers have their memory");
            assert_eq!(beaten(9, 64, 4096, 16), (7, false), "four of seven do");
            assert_eq!(beaten(9, 16, 1500, 16), (4, false), "three helpers for one of four workers");
            assert_eq!(beaten(5, 4, 128, 16), (1, false), "the only worker");
            assert_eq!(beaten(5, 64, 5000, 16), (16, false), "no idle thread");
            assert_eq!(beaten(9, 1, 900, 16), (8, false), "a segment is one block");
        }
        if clamp_workers(4) == 4 {
            assert_eq!(beaten(9, 16, 5000, 4), (4, false), "no idle thread");
        }
        // Wherever it does, helpers get four times what one takes, after everything the pipeline holds.
        for (level, seg_mib) in (5..=9).flat_map(|level| [1, 4, 16, 64, 128].map(|seg| (level, seg))) {
            for (mem_mib, threads) in (100..12_000).step_by(100).flat_map(|m| [(m, 0), (m, 8), (m, 4)]) {
                let (slots, beaten) = beaten(level, seg_mib, mem_mib, threads);
                if !beaten {
                    continue;
                }
                let at = format!("L{level}, {seg_mib} MiB segments, {mem_mib} MiB, {threads} threads: {slots} slots");
                assert!(slots >= 5 && clamp_workers(threads) >= slots + 3, "{at}");
                let budget = worker_budget_for_tier(Tier::Turbo, level, mem_mib * MIB, seg_mib * MIB);
                let helpers = 4 * uz_models::cl::turbo_helper_bytes(level, seg_mib * MIB).unwrap();
                let pipeline = (slots - 1) * budget + (3 * seg_mib + 4) * MIB;
                assert!(pipeline + helpers <= mem_mib * MIB, "{at}");
            }
        }
    }

    /// Segments are read only to count them where that can free memory for the helpers: one less
    /// than the workers at most, or one more to let a worker make way. A read error met there is
    /// returned.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    #[test]
    fn turbo_counts_segments_only_where_memory_sets_the_workers() {
        // Four blocks of level 5, the shortest segments a worker makes way for.
        let (seg, slots) = (MIB, 8);
        if clamp_workers(slots) < slots {
            return;
        }
        let data = plain_binary(2 * slots * seg);
        // Segments read before the archive header, which finds no room in the sink.
        let read = |opts: &ArchiveOptions| {
            let mut input = Cursor::new(&data);
            let mut full: &mut [u8] = &mut [];
            compress_stream(&mut input, &mut full, opts).unwrap_err();
            input.position() as usize / seg
        };
        let (house, budget) = full_house_opts(5, seg, slots);
        assert_eq!(read(&house), slots - 1);
        if clamp_workers(0) >= slots + 3 {
            let idle_threads = ArchiveOptions { threads: 0, ..house.clone() };
            assert_eq!(read(&idle_threads), slots + 1, "a worker may make way for helpers");
        }
        // Elsewhere, only the four of the dictionary lookahead.
        let roomy = ArchiveOptions { max_mem_bytes: house.max_mem_bytes + budget, ..house.clone() };
        assert_eq!(read(&roomy), 4, "the threads set the number of workers");
        let (no_helper, budget) = full_house_opts(4, seg, slots);
        assert_eq!(no_helper.max_mem_bytes / budget, slots);
        assert_eq!(read(&no_helper), 4, "level 4 starts no helper");

        /// Fails once, then looks like the end of the input.
        struct Broken(bool);
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                if std::mem::take(&mut self.0) { Err(io::Error::other("unreadable")) } else { Ok(0) }
            }
        }
        let mut input = Read::chain(&data[..5 * seg], Broken(true));
        assert!(matches!(compress_stream(&mut input, &mut Vec::new(), &house), Err(Error::Io(_))));
    }

    fn extract_segment_records(archive: &[u8]) -> (ArchiveHeader, Vec<(SegmentHeader, Vec<u8>)>) {
        let mut cur = Cursor::new(archive);
        let archive_hdr = read_archive_header(&mut cur).unwrap();
        let mut records = Vec::new();
        loop {
            let mut tag = [0u8; 1];
            std::io::Read::read_exact(&mut cur, &mut tag).unwrap();
            match tag[0] {
                RECORD_SEGMENT => {
                    let (seg_hdr, _) = read_segment_header(&mut cur, usize::MAX).unwrap();
                    let mut payload = vec![0u8; seg_hdr.stored_len as usize];
                    std::io::Read::read_exact(&mut cur, &mut payload).unwrap();
                    records.push((seg_hdr, payload));
                }
                RECORD_SHARED_DICT => {
                    assert!(records.is_empty(), "dict record after a segment");
                    let hdr = read_shared_dict_header(&mut cur).unwrap();
                    cur.set_position(cur.position() + u64::from(hdr.stored_len));
                }
                RECORD_END => {
                    let _trailer = read_end_trailer(&mut cur).unwrap();
                    break;
                }
                other => panic!("unexpected record tag 0x{other:02x}"),
            }
        }
        (archive_hdr, records)
    }

    #[test]
    fn high_l7_to_l9_reclaims_slot_slack_without_reducing_slots() {
        let seg = 4 * MIB;
        let expected = [
            (256 * MIB, 256 * MIB, 1usize),
            (512 * MIB, 512 * MIB, 1usize),
            (768 * MIB, 768 * MIB, 1usize),
            (900 * MIB, 900 * MIB, 1usize),
            (1024 * MIB, 512 * MIB, 2usize),
            (1500 * MIB, 750 * MIB, 2usize),
            (2048 * MIB, 512 * MIB, 4usize),
        ];

        for level in [7, 8, 9] {
            for &(max_mem, expected_budget, expected_slots) in &expected {
                let budget = worker_budget_for_tier(Tier::High, level, max_mem, seg);
                assert_eq!(
                    budget, expected_budget,
                    "High L{level} at {} MiB",
                    max_mem / MIB
                );
                let slots = (max_mem / budget).max(1);
                assert_eq!(slots, expected_slots);
                assert!(budget * slots <= max_mem);
                assert!(budget >= (512 * MIB).min(max_mem));
            }
        }

        // Guard against zero and sub-minimum ceilings.
        assert_eq!(worker_budget_for_tier(Tier::High, 9, 0, seg), 0);
        assert_eq!(
            worker_budget_for_tier(Tier::High, 9, MIN_MAX_MEM_BYTES, seg),
            MIN_MAX_MEM_BYTES
        );
        assert_eq!(
            worker_budget_for_tier(Tier::High, 9, MIN_MAX_MEM_BYTES / 2, seg),
            MIN_MAX_MEM_BYTES / 2
        );

        // High L1..=L6 and all other tiers remain unchanged.
        assert_eq!(worker_budget_for_tier(Tier::High, 1, 900 * MIB, seg), 64 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::High, 4, 900 * MIB, seg), 128 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::High, 5, 900 * MIB, seg), 256 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::High, 6, 900 * MIB, seg), 256 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::Balanced, 9, 900 * MIB, seg), 72 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::UltraCm, 9, 900 * MIB, seg), 256 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::Extreme, 9, 900 * MIB, seg), 512 * MIB);
        assert_eq!(worker_budget_for_tier(Tier::Hutter1T, 9, 900 * MIB, seg), 900 * MIB);

        // encode_schedule keeps these plan budgets (hence profiles); with `cc` the High worker
        // count follows the complete bound (`high_worker_count_holds_the_complete_bound_*`).
        // (ceiling MiB, level, plan budget MiB, workers with cc, workers without)
        for (mem_mib, level, budget_mib, cc_workers, plain_workers) in [
            // High L9 now holds true L9 (about 467 MiB per worker): one worker at 900 MiB.
            (900, 9, 900, 1, 1),
            (1500, 9, 750, 3, 2),
            (1024, 9, 512, 2, 2),
            (2048, 9, 512, 4, 4),
            (900, 5, 256, 9, 3),
        ] {
            let opts = ArchiveOptions {
                tier: Tier::High,
                level,
                max_mem_bytes: mem_mib * MIB,
                segment_bytes: DEFAULT_SEGMENT_BYTES,
                threads: 16,
                write_index: true,
                bypass_high_entropy: true,
            };
            let w = if !cfg!(feature = "multi-thread") {
                1
            } else if cfg!(feature = "cc") {
                clamp_workers(16).min(cc_workers)
            } else {
                clamp_workers(16).min(plain_workers)
            };
            assert_eq!(
                encode_schedule(&opts),
                (w, high_plan_budget(&opts, budget_mib * MIB), if w <= 1 { 1 } else { w + 1 }),
                "High L{level} at {mem_mib} MiB"
            );
        }
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_l9_segment_profiles_and_roundtrip_across_ceilings() {
        let data = sample_xml(120);

        // The profile is the highest whose exact bound fits the plan's room, never capped by
        // the legacy 48 % context share (which gave L8 at 900 MiB and L6 at 512 MiB).
        for (max_mem, seg_bytes, level, expected_profile, min_segments) in [
            (900 * MIB, DEFAULT_SEGMENT_BYTES, 9, 9u8, 1usize),
            (512 * MIB, DEFAULT_SEGMENT_BYTES, 9, 9u8, 1usize),
            (400 * MIB, DEFAULT_SEGMENT_BYTES, 9, 8u8, 1usize),
            (256 * MIB, DEFAULT_SEGMENT_BYTES, 9, 7u8, 1usize),
            (1500 * MIB, 8 << 10, 9, 9u8, 3usize),
            (900 * MIB, DEFAULT_SEGMENT_BYTES, 5, 5u8, 1usize),
            (900 * MIB, DEFAULT_SEGMENT_BYTES, 8, 8u8, 1usize),
        ] {
            let opts = ArchiveOptions {
                tier: Tier::High,
                level,
                max_mem_bytes: max_mem,
                segment_bytes: seg_bytes,
                threads: 16,
                write_index: true,
                bypass_high_entropy: true,
            };
            let mut archive = Vec::new();
            let info = compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
            assert!(info.segments.len() >= min_segments);
            let (arch_hdr, records) = extract_segment_records(&archive);
            assert_eq!(arch_hdr.max_mem_bytes, max_mem as u64);
            assert_eq!(records.len(), info.segments.len());
            for (seg_hdr, payload) in &records {
                assert_eq!(seg_hdr.tier, Tier::High);
                assert_eq!(seg_hdr.level, level as i8);
                assert_eq!(seg_hdr.flags, 0);
                assert_eq!(payload[0], Tier::High as u8);
                assert_eq!(
                    payload[1], expected_profile,
                    "High L{level} at {} MiB should record profile L{expected_profile}",
                    max_mem / MIB
                );
            }

            assert_eq!(inspect_archive(&mut Cursor::new(&archive)).unwrap(), info);
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&archive), &mut restored, max_mem, 16).unwrap();
            assert_eq!(restored, data);

            let mut restored_1t = Vec::new();
            decompress_stream(&mut Cursor::new(&archive), &mut restored_1t, max_mem, 1).unwrap();
            assert_eq!(restored_1t, data);
        }
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_l9_1t_and_16t_produce_byte_identical_archives() {
        let mut data = sample_xml(80);
        data.extend_from_slice(&pseudo_random(12_000, 0xCAFE_BABE_1234_5678));
        data.extend_from_slice(&sample_xml(80));

        let opts_1t = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: 1500 * MIB,
            segment_bytes: 8 << 10,
            threads: 1,
            write_index: true,
            bypass_high_entropy: true,
        };
        let opts_16t = ArchiveOptions {
            threads: 16,
            ..opts_1t.clone()
        };

        let mut arc_1t = Vec::new();
        let info_1t = compress_stream(&mut Cursor::new(&data), &mut arc_1t, &opts_1t).unwrap();
        let mut arc_16t = Vec::new();
        let info_16t = compress_stream(&mut Cursor::new(&data), &mut arc_16t, &opts_16t).unwrap();

        assert_eq!(arc_1t, arc_16t);
        assert_eq!(info_1t, info_16t);
        assert!(info_1t.segments.len() >= 4);

        let (_, records) = extract_segment_records(&arc_16t);
        assert!(
            records.iter().any(|(h, p)| h.flags == 0 && p[1] == 9),
            "coded segments should use the L9 profile at 1500 MiB"
        );
        assert!(
            records.iter().any(|(h, _)| (h.flags & SEG_FLAG_BYPASS_STORE) != 0),
            "high-entropy segment should trigger bypass store"
        );

        let mut restored = Vec::new();
        decompress_stream(&mut Cursor::new(&arc_16t), &mut restored, 1500 * MIB, 16).unwrap();
        assert_eq!(restored, data);
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_l9_low_decode_ceiling_returns_clean_invalid_input() {
        let data = sample_xml(80);
        let opts = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: 900 * MIB,
            segment_bytes: DEFAULT_SEGMENT_BYTES,
            threads: 16,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
        let (_, records) = extract_segment_records(&archive);
        assert_eq!(records[0].1[1], 9);

        // The smallest decode ceiling whose plan holds the recorded L9 profile, to the byte.
        let len = records[0].0.transformed_len as usize;
        let fits = |mem: usize| {
            let plan = MemoryPlan::compute(mem, len, records[0].0.desc.kind, Tier::High);
            uz_models::cc::decode_fits(&plan, len, 9)
        };
        let (mut lo, mut hi) = (MIN_MAX_MEM_BYTES, 900 * MIB);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) { hi = mid } else { lo = mid + 1 }
        }
        let edge = lo;
        assert!(edge > 460 * MIB && edge < 512 * MIB, "L9 decode edge {edge}");
        for threads in [1usize, 16usize] {
            for dec_mem in [edge, 512 * MIB] {
                let mut out = Vec::new();
                decompress_stream(&mut Cursor::new(&archive), &mut out, dec_mem, threads).unwrap();
                assert!(out == data, "{dec_mem} B {threads}T");
            }
        }

        // Below it, a clean refusal: never a lower profile.
        for dec_mem in [edge - 1, 460 * MIB, 400 * MIB] {
            for threads in [1usize, 16usize] {
                let mut out = Vec::new();
                let err = decompress_stream(&mut Cursor::new(&archive), &mut out, dec_mem, threads)
                    .unwrap_err();
                assert!(
                    matches!(err, Error::InvalidInput(_)),
                    "expected InvalidInput at {} MiB ({threads}T), got {err:?}",
                    dec_mem / MIB
                );
                let verr = verify_stream(&mut Cursor::new(&archive), dec_mem, threads).unwrap_err();
                assert!(matches!(verr, Error::InvalidInput(_)));
            }
        }
    }

    /// Plan budget, highest selectable profile and worker count of High L9 at `max_mem`.
    #[cfg(feature = "cc")]
    fn high_l9_schedule(max_mem: usize, seg: usize) -> (usize, i32, HighEncodeSchedule) {
        let opts = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: max_mem,
            segment_bytes: seg,
            threads: 16,
            write_index: true,
            bypass_high_entropy: true,
        };
        let budget = high_plan_budget(&opts, worker_budget_for_tier(Tier::High, 9, max_mem, seg));
        let window = seg.min(max_segment_window_for_budget(budget));
        let s = high_encode_schedule(16, max_mem, budget, 9, window);
        (budget, uz_models::cc::max_profile(budget, 9), s)
    }

    #[cfg(all(feature = "cc", feature = "multi-thread"))]
    #[test]
    fn high_l9_at_900m_runs_one_true_l9_worker() {
        let opts = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: 900 * MIB,
            segment_bytes: DEFAULT_SEGMENT_BYTES,
            threads: 16,
            write_index: true,
            bypass_high_entropy: true,
        };
        let (workers, budget, in_flight) = encode_schedule(&opts);
        // The plan of every segment (hence its profile) is the one worker's 900 MiB plan, less
        // the reader buffer and the worker's fixed allocations.
        let side = high_raw_capacity(DEFAULT_SEGMENT_BYTES) + HIGH_MAIN_FIXED + HIGH_WORKER_FIXED;
        assert_eq!(worker_budget_for_tier(Tier::High, 9, 900 * MIB, DEFAULT_SEGMENT_BYTES), 900 * MIB);
        assert_eq!(budget, 900 * MIB - side);
        // True L9 (about 467 MiB per worker with its transform and stack): two do not fit.
        assert_eq!(uz_models::cc::max_profile(budget, 9), 9);
        assert_eq!(workers, 1);
        assert_eq!(in_flight, 1);
        // High L8 asked keeps the two L8 workers of A1 under the same ceiling.
        let l8 = encode_schedule(&ArchiveOptions { level: 8, ..opts.clone() });
        assert_eq!(l8, (2.min(clamp_workers(16)), budget, if clamp_workers(16) > 1 { 3 } else { 1 }));
        assert_eq!(uz_models::cc::max_profile(budget, 8), 8);
        // Threads change concurrency only.
        let one = encode_schedule(&ArchiveOptions { threads: 1, ..opts.clone() });
        assert_eq!(one, (1, budget, 1));
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_worker_count_holds_the_complete_bound_at_every_ceiling() {
        // (ceiling MiB, `worker_budget_for_tier` MiB, highest profile, workers at 16 threads).
        // The plan is that budget capped at the ceiling less one worker's side allocations.
        let side = high_raw_capacity(DEFAULT_SEGMENT_BYTES) + HIGH_MAIN_FIXED + HIGH_WORKER_FIXED;
        let expected = [
            (256, 256, 7, 1),
            (512, 512, 9, 1),
            (899, 899, 9, 1),
            (900, 900, 9, 1),
            (1023, 1023, 9, 2),
            (1024, 512, 9, 2),
            (1500, 750, 9, 3),
        ];
        for (mem_mib, budget_mib, profile, workers) in expected {
            let mem = mem_mib * MIB;
            let (budget, max_profile, s) = high_l9_schedule(mem, DEFAULT_SEGMENT_BYTES);
            assert_eq!(worker_budget_for_tier(Tier::High, 9, mem, DEFAULT_SEGMENT_BYTES), budget_mib * MIB);
            assert_eq!(budget, (budget_mib * MIB).min(mem - side), "{mem_mib} MiB: plan budget");
            assert_eq!(max_profile, profile, "{mem_mib} MiB: profile");
            assert_eq!(s.workers, workers, "{mem_mib} MiB: workers ({s:?})");
            let f = s.footprint;
            assert!(f.total(s.workers).unwrap() <= mem, "{mem_mib} MiB: {} > ceiling", f.total(s.workers).unwrap());
            assert!(s.workers == 16 || f.total(s.workers + 1).unwrap() > mem, "{mem_mib} MiB: one more fits");
            // Each worker covers the worst profile its plan may select, transform included. A
            // profile is selected only while it fits the plan's room (L7 at 256 MiB fits
            // short segments, not 4 MiB ones), so the room caps what it holds.
            let room = uz_models::cc::codec_room(&MemoryPlan::compute(budget, 1, StreamKind::Generic, Tier::High));
            let codec = uz_models::cc::encode_bytes(profile, s.max_transformed).min(room);
            assert!(f.per_worker >= codec + HIGH_WORKER_FIXED);
            assert!(f.per_worker >= DEFAULT_SEGMENT_BYTES * (HIGH_FWD_TRANSFORM_FACTOR + 1));
        }

        // Every ceiling, MiB by MiB: the admitted profile with its worker count (one at least)
        // stays under the ceiling, the reader buffer and the pipeline included.
        for mem_mib in 96..=2048 {
            let mem = mem_mib * MIB;
            let (_, _, s) = high_l9_schedule(mem, DEFAULT_SEGMENT_BYTES);
            let total = s.footprint.total(s.workers).unwrap();
            assert!(total <= mem, "{mem_mib} MiB: {} workers hold {total}", s.workers);
        }

        // The computed boundaries, to the byte, with the 900 MiB plan.
        let (budget, _, s) = high_l9_schedule(900 * MIB, DEFAULT_SEGMENT_BYTES);
        let window = DEFAULT_SEGMENT_BYTES;
        for w in [2usize, 3, 4] {
            let edge = s.footprint.total(w).unwrap();
            assert_eq!(high_encode_schedule(16, edge, budget, 9, window).workers, w);
            assert_eq!(high_encode_schedule(16, edge - 1, budget, 9, window).workers, w - 1);
            assert_eq!(high_encode_schedule(w - 1, edge, budget, 9, window).workers, w - 1);
        }
        assert_eq!(high_encode_schedule(16, 0, budget, 9, window).workers, 1);
        assert_eq!(high_encode_schedule(0, usize::MAX, budget, 9, window).workers, 1);
        assert!(high_encode_schedule(16, usize::MAX, budget, 9, window).workers == 16);
        // No overflow at the extremes.
        let huge = high_encode_schedule(16, usize::MAX, usize::MAX, 9, usize::MAX);
        assert_eq!(huge.workers, 1);
    }

    #[cfg(feature = "cb")]
    #[test]
    fn cb_worker_count_scales_beyond_legacy_18x_budget() {
        for (mem_mib, seg_mib, min_enc, min_dec) in [
            (256usize, 4usize, 3usize, 3usize),
            (576, 16, 3, 3),
            (900, 24, 3, 3),
            (1024, 24, 3, 4),
            (2048, 24, 7, 8),
        ] {
            let mem = mem_mib * MIB;
            let seg = seg_mib * MIB;
            let enc = cb_encode_schedule(16, mem, 9, seg);
            let enc_total = enc.footprint.total(enc.workers).unwrap();
            assert!(enc_total <= mem, "{mem_mib}/{seg_mib}: enc total {enc_total} > {mem}");
            assert!(
                enc.workers >= min_enc,
                "{mem_mib}/{seg_mib}: enc workers {} < {min_enc}",
                enc.workers
            );

            let hdr = ArchiveHeader {
                version: CONTAINER_VERSION,
                flags: 0,
                max_mem_bytes: mem as u64,
                default_seg_bytes: seg as u32,
                total_orig_bytes_hint: None,
            };
            let dec = CbDecodeSchedule::new(16, mem, &hdr, 9);
            let dec_total = dec.footprint.total(dec.workers).unwrap();
            assert!(dec_total <= mem, "{mem_mib}/{seg_mib}: dec total {dec_total} > {mem}");
            assert!(
                dec.workers >= min_dec,
                "{mem_mib}/{seg_mib}: dec workers {} < {min_dec}",
                dec.workers
            );
        }
        let huge = cb_encode_schedule(16, usize::MAX, 9, usize::MAX);
        assert_eq!(huge.workers, 1);
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_l9_implicit_window_keeps_profile_workers_and_ceiling() {
        // (ceiling MiB, window MiB): the reference ceilings of the memory plan tests.
        for (mem_mib, seg_mib) in [
            (64, 4),
            (256, 4),
            // A full 8 MiB segment needs more than the 512 MiB plan leaves for L9 (it would
            // fall back to L8, as 4 MiB segments do not): 4 MiB until 520 MiB.
            (512, 4),
            (519, 4),
            (520, 8),
            (552, 8),
            (553, 16),
            (646, 16),
            (647, 32),
            (899, 32),
            (900, 32),
            (939, 32),
            // From 940 MiB 4 MiB segments decode two at a time, and from 1008 MiB they also
            // encode two at a time: fewer, longer segments would leave a worker idle.
            (940, 4),
            (1023, 4),
            (1024, 4),
            (1500, 4),
            (2048, 4),
            (4096, 4),
        ] {
            assert_eq!(select_high_segment_bytes(9, mem_mib * MIB), seg_mib * MIB, "{mem_mib} MiB");
        }
        // Every ceiling: the chosen window keeps the 4 MiB profile and worker counts, and the
        // complete bound of its workers stays within the ceiling in both directions.
        for mem_mib in 64..=2560 {
            let mem = mem_mib * MIB;
            let seg = select_high_segment_bytes(9, mem);
            let Some((_, profile, enc, dec)) = high_window_outcome(9, mem, DEFAULT_SEGMENT_BYTES) else {
                assert_eq!(seg, DEFAULT_SEGMENT_BYTES, "{mem_mib} MiB");
                continue;
            };
            let (window, p, e, d) = high_window_outcome(9, mem, seg).unwrap();
            // Same profiles for a short segment and for one that fills the window.
            assert_eq!((window, p), (seg, profile), "{mem_mib} MiB");
            // The decoder admits a full segment at that profile under the same ceiling (its
            // plan is the whole ceiling: one High plan per segment, the slot count does the rest).
            let full = high_transformed_cap(seg);
            let plan = MemoryPlan::compute(mem, full, StreamKind::Generic, Tier::High);
            assert!(uz_models::cc::decode_fits(&plan, full, p.1), "{mem_mib} MiB: decode refused");
            // Only where segments already run one at a time in both directions.
            if seg != DEFAULT_SEGMENT_BYTES {
                assert_eq!((enc, dec, e, d), (1, 1, 1, 1), "{mem_mib} MiB");
            }
        }
        // The 32 MiB edge to the byte: its single worker's complete bound.
        let (mut lo, mut hi) = (646 * MIB, 647 * MIB);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if select_high_segment_bytes(9, mid) == 32 * MIB { hi = mid } else { lo = mid + 1 }
        }
        let edge = lo;
        assert_eq!(select_high_segment_bytes(9, edge), 32 * MIB);
        assert_eq!(select_high_segment_bytes(9, edge - 1), 16 * MIB);
        let (budget, _, s) = high_l9_schedule(edge, 32 * MIB);
        assert_eq!(s.footprint.total(1), Some(edge));
        assert_eq!(uz_models::cc::max_profile(budget, 9), 9);
        // Lower levels and absurd ceilings are handled without overflow.
        for level in 1..=8 {
            assert!(HIGH_IMPLICIT_WINDOWS.contains(&select_high_segment_bytes(level, 900 * MIB))
                || select_high_segment_bytes(level, 900 * MIB) == DEFAULT_SEGMENT_BYTES);
        }
        assert_eq!(select_high_segment_bytes(9, 0), DEFAULT_SEGMENT_BYTES);
        let _ = select_high_segment_bytes(9, usize::MAX);
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_decode_slots_come_from_the_header_not_the_first_segment() {
        // A 900 MiB High L9 archive may hold true L9: one slot at 900 MiB, three at 1500.
        let hdr_900 = ArchiveHeader {
            version: CONTAINER_VERSION,
            flags: 0,
            max_mem_bytes: (900 * MIB) as u64,
            default_seg_bytes: DEFAULT_SEGMENT_BYTES as u32,
            total_orig_bytes_hint: None,
        };
        assert_eq!(HighDecodeSchedule::new(16, 900 * MIB, &hdr_900, 9).workers, 1);
        assert_eq!(HighDecodeSchedule::new(16, 1500 * MIB, &hdr_900, 9).workers, 3);
        // A 400 MiB one holds at most L8 (its plan cannot admit L9): two slots at 900 MiB.
        let hdr = ArchiveHeader { max_mem_bytes: (400 * MIB) as u64, ..hdr_900 };
        let h = HighDecodeSchedule::new(16, 900 * MIB, &hdr, 9);
        assert_eq!(h.workers, 2);
        assert!(h.footprint.total(2).unwrap() <= 900 * MIB && h.footprint.total(3).unwrap() > 900 * MIB);
        assert_eq!(HighDecodeSchedule::new(16, 512 * MIB, &hdr, 9).workers, 1);

        let seg = DEFAULT_SEGMENT_BYTES as u32;
        let header = |flags: u8, tier: Tier, stored: u32| SegmentHeader {
            orig_len: seg,
            transformed_len: seg,
            stored_len: stored,
            orig_crc32: 0,
            tier,
            level: 9,
            flags,
            desc: StreamDescriptor::generic(StreamKind::Text),
        };
        let payload = |profile: u8, len: usize| {
            let mut p = vec![0u8; len];
            p[0] = Tier::High as u8;
            p[1] = profile;
            p
        };
        // A stored first segment yields the same slots as a coded one.
        let stored = header(SEG_FLAG_BYPASS_STORE, Tier::High, seg);
        let raw = vec![0u8; seg as usize];
        assert_eq!(high_decode_schedule(&stored, &raw, &hdr, 900 * MIB, 16).map(|h| h.workers), Some(2.min(clamp_workers(16))));
        let coded = header(0, Tier::High, seg / 2);
        let l8 = payload(8, seg as usize / 2);
        assert_eq!(
            high_decode_schedule(&coded, &l8, &hdr, 900 * MIB, 16),
            high_decode_schedule(&stored, &raw, &hdr, 900 * MIB, 16)
        );
        assert!(h.fits(&coded, &l8));
        assert!(h.fits(&coded, &payload(0, seg as usize + 10)));
        // A profile above the header's (L9 needs 451 MiB of tables) decodes alone, at its level.
        assert!(!h.fits(&coded, &payload(9, seg as usize / 2)));
        assert!(!h.fits(&coded, &[Tier::Turbo as u8, 1]));
        assert!(!h.fits(&header(0, Tier::Turbo, seg / 2), &l8));
        let mut long = header(0, Tier::High, seg / 2);
        long.orig_len = seg * 2;
        assert!(!h.fits(&long, &l8));
        assert!(high_decode_schedule(&header(0, Tier::Balanced, 64), &l8[..64], &hdr, 900 * MIB, 16).is_none());
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_gate_runs_a_longer_segment_alone() {
        let gate = HighGate {
            lock: std::sync::RwLock::new(()),
            max_transformed: 100,
        };
        let a = gate.enter(100);
        let b = gate.enter(1);
        assert!(matches!((&a, &b), (HighGuard::Shared(_), HighGuard::Shared(_))));
        assert!(gate.lock.try_write().is_err(), "a longer segment waits for the others");
        drop((a, b));
        let alone = gate.enter(101);
        assert!(matches!(alone, HighGuard::Alone(_)));
        assert!(gate.lock.try_read().is_err(), "nothing runs beside it");
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_archives_are_thread_invariant_and_restore_at_every_ceiling() {
        let mut data = sample_xml(500);
        data.extend_from_slice(&pseudo_random(40_000, 0x5EED));
        data.extend_from_slice(&sample_xml(70)); // short tail segment
        // (ceiling MiB, recorded profile)
        for (mem_mib, profile) in [(256, 7u8), (400, 8), (512, 9), (899, 9), (900, 9), (1023, 9), (1024, 9), (1500, 9)] {
            let mem = mem_mib * MIB;
            for write_index in [true, false] {
                let opts = |threads| ArchiveOptions {
                    tier: Tier::High,
                    level: 9,
                    max_mem_bytes: mem,
                    segment_bytes: 32 << 10,
                    threads,
                    write_index,
                    bypass_high_entropy: true,
                };
                let mut arc_1t = Vec::new();
                let info = compress_stream(&mut Cursor::new(&data), &mut arc_1t, &opts(1)).unwrap();
                let mut arc_16t = Vec::new();
                let info_16t = compress_stream(&mut Cursor::new(&data), &mut arc_16t, &opts(16)).unwrap();
                assert!(arc_1t == arc_16t, "{mem_mib} MiB index {write_index}: 1T != 16T");
                assert_eq!(info, info_16t);
                let (_, records) = extract_segment_records(&arc_16t);
                assert!(records.len() >= 4);
                assert!(records.iter().any(|(h, _)| h.flags & SEG_FLAG_BYPASS_STORE != 0));
                for (h, p) in records.iter().filter(|(h, _)| h.flags == 0) {
                    assert!(p[1] == profile || p[1] == 0, "{mem_mib} MiB: profile {} ({h:?})", p[1]);
                }
                assert!(records.iter().any(|(h, p)| h.flags == 0 && p[1] == profile));
                if write_index {
                    assert_eq!(inspect_archive(&mut Cursor::new(&arc_16t)).unwrap(), info);
                }
                for threads in [1usize, 16] {
                    let mut restored = Vec::new();
                    let dinfo = decompress_stream(&mut Cursor::new(&arc_16t), &mut restored, mem, threads).unwrap();
                    assert!(restored == data, "{mem_mib} MiB {threads}T: restore");
                    assert_eq!(dinfo, info);
                    assert_eq!(verify_stream(&mut Cursor::new(&arc_16t), mem, threads).unwrap(), info);
                }
            }
        }

        // Empty input: no segment, no worker.
        let opts = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: 900 * MIB,
            segment_bytes: DEFAULT_SEGMENT_BYTES,
            threads: 16,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut empty = Vec::new();
        let info = compress_stream(&mut Cursor::new(&[] as &[u8]), &mut empty, &opts).unwrap();
        assert!(info.segments.is_empty());
        let mut restored = Vec::new();
        decompress_stream(&mut Cursor::new(&empty), &mut restored, 900 * MIB, 16).unwrap();
        assert!(restored.is_empty());
    }

    #[cfg(feature = "cc")]
    #[test]
    fn high_segment_above_its_slot_decodes_alone_at_its_recorded_profile() {
        // A stored first segment, then L9 segments in an archive whose header claims 300 MiB
        // (slots sized for L7): the L9 segments must decode alone, never at a lower level.
        let mut data = pseudo_random(32 << 10, 0xD00D);
        data.extend_from_slice(&sample_xml(600));
        let opts = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: 900 * MIB,
            segment_bytes: 32 << 10,
            threads: 16,
            write_index: false,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        let info = compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
        let (mut arch_hdr, records) = extract_segment_records(&archive);
        assert!(records[0].0.flags & SEG_FLAG_BYPASS_STORE != 0);
        assert!(records.len() >= 3 && records[1..].iter().all(|(_, p)| p[1] == 9));

        arch_hdr.max_mem_bytes = (300 * MIB) as u64;
        assert_eq!(uz_models::cc::max_profile(worker_budget_for_tier(Tier::High, 9, 300 * MIB, 32 << 10), 9), 7);
        let mut relabeled = Vec::new();
        write_archive_header(&mut relabeled, &arch_hdr).unwrap();
        for (h, p) in &records {
            write_segment_record(&mut relabeled, h, p).unwrap();
        }
        write_end_trailer(
            &mut relabeled,
            &EndTrailer {
                total_orig_bytes: info.total_orig_bytes,
                segment_count: records.len() as u32,
                global_crc32: info.global_crc32,
            },
        )
        .unwrap();
        let first = high_decode_schedule(&records[0].0, &records[0].1, &arch_hdr, 900 * MIB, 16).unwrap();
        assert!(!first.fits(&records[1].0, &records[1].1));
        for threads in [1usize, 16] {
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&relabeled), &mut restored, 900 * MIB, threads).unwrap();
            assert!(restored == data, "{threads}T");
            // At 460 MiB the plan cannot admit L9: a clean error, not a lower level.
            let err = decompress_stream(&mut Cursor::new(&relabeled), &mut Vec::new(), 460 * MIB, threads)
                .unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{threads}T: {err:?}");
        }

        // Truncated archives fail cleanly at every thread count.
        for cut in [1, ARCHIVE_HEADER_LEN, archive.len() / 2, archive.len() - 1] {
            for threads in [1usize, 16] {
                let r = decompress_stream(&mut Cursor::new(&archive[..cut]), &mut Vec::new(), 900 * MIB, threads);
                assert!(r.is_err(), "cut {cut} {threads}T");
            }
        }
    }

    #[cfg(feature = "cc")]
    #[test]
    fn legacy_l6_in_900m_archive_decodes_at_900m_and_512m() {
        let data = sample_xml(80);
        // Simulate a legacy High L9 archive encoded with a small worker budget (profile L6:
        // 200 MiB now, 512 MiB under the legacy rule) while recording max_mem_bytes = 900 MiB
        // in the archive header.
        let opts = ArchiveOptions {
            tier: Tier::High,
            level: 9,
            max_mem_bytes: 200 * MIB,
            segment_bytes: DEFAULT_SEGMENT_BYTES,
            threads: 1,
            write_index: false,
            bypass_high_entropy: true,
        };
        let mut old_archive = Vec::new();
        let info = compress_stream(&mut Cursor::new(&data), &mut old_archive, &opts).unwrap();
        let (mut arch_hdr, records) = extract_segment_records(&old_archive);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].0.level, 9);
        assert_eq!(records[0].1[1], 6);

        arch_hdr.max_mem_bytes = (900 * MIB) as u64;

        let mut legacy_900m = Vec::new();
        write_archive_header(&mut legacy_900m, &arch_hdr).unwrap();
        write_segment_record(&mut legacy_900m, &records[0].0, &records[0].1).unwrap();
        write_end_trailer(
            &mut legacy_900m,
            &EndTrailer {
                total_orig_bytes: info.total_orig_bytes,
                segment_count: 1,
                global_crc32: info.global_crc32,
            },
        )
        .unwrap();

        for dec_mem in [900 * MIB, 512 * MIB] {
            for threads in [1usize, 4usize] {
                let mut restored = Vec::new();
                decompress_stream(&mut Cursor::new(&legacy_900m), &mut restored, dec_mem, threads)
                    .unwrap();
                assert_eq!(restored, data);
            }
        }

        // What A1 and earlier wrote for High L9 at 900 MiB: segment level 9, profile L8. It
        // keeps decoding at 900 MiB and below, down to the smaller L8 decode bound.
        let l8_opts = ArchiveOptions { level: 8, max_mem_bytes: 900 * MIB, ..opts };
        let mut l8_archive = Vec::new();
        compress_stream(&mut Cursor::new(&data), &mut l8_archive, &l8_opts).unwrap();
        let (l8_hdr, mut l8_records) = extract_segment_records(&l8_archive);
        assert_eq!(l8_records[0].1[1], 8);
        l8_records[0].0.level = 9;
        let mut a1_900m = Vec::new();
        write_archive_header(&mut a1_900m, &l8_hdr).unwrap();
        write_segment_record(&mut a1_900m, &l8_records[0].0, &l8_records[0].1).unwrap();
        write_end_trailer(
            &mut a1_900m,
            &EndTrailer {
                total_orig_bytes: info.total_orig_bytes,
                segment_count: 1,
                global_crc32: info.global_crc32,
            },
        )
        .unwrap();
        for dec_mem in [900 * MIB, 512 * MIB, 400 * MIB, 330 * MIB] {
            for threads in [1usize, 16usize] {
                let mut restored = Vec::new();
                decompress_stream(&mut Cursor::new(&a1_900m), &mut restored, dec_mem, threads).unwrap();
                assert!(restored == data, "A1 archive at {} MiB {threads}T", dec_mem / MIB);
            }
        }
    }

    #[cfg(all(feature = "cl", feature = "cc"))]
    #[test]
    fn mixed_tier_turbo_plus_high_l9_roundtrip_and_low_mem_rejection() {
        let part_cl = sample_xml(60);
        let part_cc = sample_xml(70);

        let mut arc_cl = Vec::new();
        let info_cl = compress_stream(
            &mut Cursor::new(&part_cl),
            &mut arc_cl,
            &ArchiveOptions {
                tier: Tier::Turbo,
                level: 3,
                max_mem_bytes: 900 * MIB,
                segment_bytes: DEFAULT_SEGMENT_BYTES,
                threads: 1,
                write_index: false,
                bypass_high_entropy: true,
            },
        )
        .unwrap();

        let mut arc_cc = Vec::new();
        let info_cc = compress_stream(
            &mut Cursor::new(&part_cc),
            &mut arc_cc,
            &ArchiveOptions {
                tier: Tier::High,
                level: 9,
                max_mem_bytes: 900 * MIB,
                segment_bytes: DEFAULT_SEGMENT_BYTES,
                threads: 1,
                write_index: false,
                bypass_high_entropy: true,
            },
        )
        .unwrap();

        let (_, recs_cl) = extract_segment_records(&arc_cl);
        let (_, recs_cc) = extract_segment_records(&arc_cc);
        assert_eq!(recs_cc[0].1[1], 9);

        let mut expected = part_cl.clone();
        expected.extend_from_slice(&part_cc);

        let mut mixed = Vec::new();
        write_archive_header(
            &mut mixed,
            &ArchiveHeader {
                version: CONTAINER_VERSION,
                flags: 0,
                max_mem_bytes: (900 * MIB) as u64,
                default_seg_bytes: DEFAULT_SEGMENT_BYTES as u32,
                total_orig_bytes_hint: None,
            },
        )
        .unwrap();
        write_segment_record(&mut mixed, &recs_cl[0].0, &recs_cl[0].1).unwrap();
        write_segment_record(&mut mixed, &recs_cc[0].0, &recs_cc[0].1).unwrap();
        let combined_crc = crc32_combine(
            info_cl.global_crc32,
            info_cc.global_crc32,
            info_cc.total_orig_bytes,
        );
        write_end_trailer(
            &mut mixed,
            &EndTrailer {
                total_orig_bytes: info_cl.total_orig_bytes + info_cc.total_orig_bytes,
                segment_count: 2,
                global_crc32: combined_crc,
            },
        )
        .unwrap();

        for threads in [1usize, 16usize] {
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&mixed), &mut restored, 900 * MIB, threads).unwrap();
            assert_eq!(restored, expected);

            let mut too_low = Vec::new();
            let err =
                decompress_stream(&mut Cursor::new(&mixed), &mut too_low, 460 * MIB, threads)
                    .unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)));
        }
    }

    #[cfg(all(feature = "cl", feature = "cb"))]
    #[test]
    fn scheduler_forwards_level_to_dag_and_keeps_1t_16t_bit_identical() {
        const SYLLABLES: [&str; 16] = [
            "ka", "lo", "mi", "ra", "te", "su", "no", "vi",
            "pa", "de", "ru", "ba", "li", "mo", "ta", "ne",
        ];
        let mut seed = 12345u32;
        let mut next_prose = |bytes: usize| -> String {
            let mut s = String::with_capacity(bytes + 32);
            while s.len() < bytes {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let r = (seed >> 8) % 1500;
                let id = r * r / 1500;
                let mut v = id + 7;
                for _ in 0..(2 + id % 3) {
                    s.push_str(SYLLABLES[(v % 16) as usize]);
                    v = v / 16 + id.wrapping_mul(3);
                }
                if id.is_multiple_of(5) {
                    s.push_str("ing");
                }
                s.push(if (seed >> 4).is_multiple_of(9) { '.' } else { ' ' });
                if (seed >> 4).is_multiple_of(9) {
                    s.push(' ');
                }
            }
            s
        };
        let mut data = Vec::with_capacity(2_600_000);
        for i in 0..8_500usize {
            let body = next_prose(220 + (i % 40));
            data.extend_from_slice(
                format!(
                    "  <page>\n    <title>Article {i}</title>\n    <text>{body}</text>\n  </page>\n"
                )
                .as_bytes(),
            );
        }
        assert!(data.len() > 2 * MIB);

        for (tier, low_lvl, high_lvl, expected_high_repr) in [
            (
                Tier::Turbo,
                5,
                9,
                uz_transforms::repr::REPR_RO_PRED_WRT,
            ),
            (
                Tier::Balanced,
                5,
                9,
                uz_transforms::dag::REPR_REORDER_WRT_CM,
            ),
        ] {
            let low_opts = ArchiveOptions {
                tier,
                level: low_lvl,
                max_mem_bytes: 256 * MIB,
                segment_bytes: 1_200_000,
                threads: 1,
                write_index: true,
                bypass_high_entropy: true,
            };
            let mut low_arc = Vec::new();
            let low_info =
                compress_stream(&mut Cursor::new(&data), &mut low_arc, &low_opts).unwrap();
            assert!(low_info.segments.len() >= 2);
            let (_, low_recs) = extract_segment_records(&low_arc);
            let first_len = low_recs[0].0.orig_len as usize;
            let first_scan = uz_transforms::scan_segment(&data[..first_len]);
            let (_, base_desc) = uz_transforms::dag::apply_owned_mt(
                data[..first_len].to_vec(),
                tier,
                first_scan.kind,
                1,
            );
            // A segment coded against the shared dictionary keeps the legacy repr id but its
            // stream lengths differ, so only a legacy-coded first segment compares in full.
            if low_recs[0].0.flags & SEG_FLAG_SHARED_WRT_DICT == 0 {
                assert_eq!(low_recs[0].0.desc, base_desc, "{tier:?} L{low_lvl}");
            } else {
                assert_eq!(low_recs[0].0.desc.repr_id, base_desc.repr_id, "{tier:?} L{low_lvl}");
            }
            assert_ne!(low_recs[0].0.desc.repr_id, expected_high_repr);

            let high_1t_opts = ArchiveOptions {
                level: high_lvl,
                threads: 1,
                ..low_opts.clone()
            };
            let high_16t_opts = ArchiveOptions {
                threads: 16,
                ..high_1t_opts.clone()
            };
            let mut arc_1t = Vec::new();
            let info_1t =
                compress_stream(&mut Cursor::new(&data), &mut arc_1t, &high_1t_opts).unwrap();
            let mut arc_16t = Vec::new();
            let info_16t =
                compress_stream(&mut Cursor::new(&data), &mut arc_16t, &high_16t_opts).unwrap();

            assert_eq!(arc_1t, arc_16t, "{tier:?} L{high_lvl} 1T vs 16T");
            assert_eq!(info_1t, info_16t);
            let (_, high_recs) = extract_segment_records(&arc_16t);
            assert!(high_recs.len() >= 2);
            assert_eq!(high_recs[0].0.desc.repr_id, expected_high_repr, "{tier:?} L{high_lvl}");

            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_16t), &mut restored, 256 * MIB, 16).unwrap();
            assert_eq!(restored, data);
        }
    }

    /// Prose over a shared Zipf vocabulary of common English words plus a long tail of
    /// syllable words, so every segment selects the same pred_wrt word list.
    fn shared_vocab_prose(bytes: usize, mut seed: u32) -> Vec<u8> {
        const COMMON: [&str; 48] = [
            "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with", "be",
            "by", "on", "not", "he", "this", "are", "or", "his", "from", "at", "which", "but",
            "have", "an", "had", "they", "you", "were", "their", "one", "all", "we", "can", "her",
            "has", "there", "been", "if", "more", "when", "will", "would", "who", "so", "no",
        ];
        const SYLLABLES: [&str; 20] = [
            "ka", "lo", "mi", "ra", "te", "su", "no", "vi", "pa", "de", "ru", "ba", "li", "mo",
            "ta", "ne", "gor", "sel", "tin", "war",
        ];
        let mut vocab: Vec<String> = COMMON.iter().map(|w| (*w).to_string()).collect();
        for i in 0..3000u32 {
            let mut w = String::new();
            let mut v = i.wrapping_mul(2_654_435_761) >> 7;
            for _ in 0..(2 + i % 3) {
                w.push_str(SYLLABLES[(v % 20) as usize]);
                v /= 20;
            }
            vocab.push(w);
        }
        let mut out = Vec::with_capacity(bytes + 64);
        let mut start = true;
        while out.len() < bytes {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let r = f64::from(seed >> 8) / f64::from(1u32 << 24);
            let idx = ((vocab.len() as f64).powf(r) as usize).saturating_sub(1);
            let word = &vocab[idx];
            if start {
                let mut c = word.chars();
                if let Some(f) = c.next() {
                    out.extend(f.to_uppercase().to_string().bytes());
                    out.extend(c.as_str().bytes());
                }
                start = false;
            } else {
                out.extend_from_slice(word.as_bytes());
            }
            match (seed >> 4) % 23 {
                0 => {
                    out.extend_from_slice(b".\n");
                    start = true;
                }
                1 | 2 => {
                    out.extend_from_slice(b". ");
                    start = true;
                }
                3 => out.extend_from_slice(b", "),
                _ => out.push(b' '),
            }
        }
        out
    }

    fn shared_dict_opts(tier: Tier, level: i32, threads: usize) -> ArchiveOptions {
        ArchiveOptions {
            tier,
            level,
            max_mem_bytes: 256 * MIB,
            segment_bytes: 600_000,
            threads,
            write_index: true,
            bypass_high_entropy: true,
        }
    }

    fn encode_bytes(data: &[u8], opts: &ArchiveOptions) -> (Vec<u8>, ArchiveInfo) {
        let mut arc = Vec::new();
        let info = compress_stream(&mut Cursor::new(data), &mut arc, opts).unwrap();
        (arc, info)
    }

    #[test]
    fn shared_dict_archive_roundtrips_through_every_reader_and_is_thread_invariant() {
        let data = shared_vocab_prose(2_400_000, 7);
        for (tier, level) in [(Tier::Turbo, 6), (Tier::Turbo, 9), (Tier::Balanced, 9)] {
            let (arc_1t, info_1t) = encode_bytes(&data, &shared_dict_opts(tier, level, 1));
            let (arc_16t, info_16t) = encode_bytes(&data, &shared_dict_opts(tier, level, 16));
            assert_eq!(arc_1t, arc_16t, "{tier:?} L{level} 1T vs 16T");
            assert_eq!(info_1t, info_16t);
            assert_ne!(
                info_1t.flags & ARCHIVE_FLAG_SHARED_DICT,
                0,
                "{tier:?} L{level} should share a dictionary"
            );
            assert!(info_1t.segments.len() >= 4);
            assert!(
                info_1t.segments.iter().any(|s| s.flags & SEG_FLAG_SHARED_WRT_DICT != 0),
                "{tier:?} L{level}: no segment uses the dictionary"
            );
            assert_eq!(arc_1t[ARCHIVE_HEADER_LEN], RECORD_SHARED_DICT);

            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_1t), &mut restored, 256 * MIB, 16).unwrap();
            assert_eq!(restored, data, "{tier:?} L{level}");
            let mut restored_1t = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_1t), &mut restored_1t, 256 * MIB, 1).unwrap();
            assert_eq!(restored_1t, data);
            let verified = verify_stream(&mut Cursor::new(&arc_1t), 256 * MIB, 4).unwrap();
            assert_eq!(verified.global_crc32, info_1t.global_crc32);
            assert_eq!(crate::compat::decompress_bytes(&arc_1t, 256 * MIB, 4).unwrap(), data);

            let inspected = inspect_archive(&mut Cursor::new(&arc_1t)).unwrap();
            assert!(inspected.has_index);
            assert_eq!(inspected.segments, info_1t.segments);

            let unindexed_opts = ArchiveOptions {
                write_index: false,
                ..shared_dict_opts(tier, level, 4)
            };
            let (arc_noidx, _) = encode_bytes(&data, &unindexed_opts);
            let inspected = inspect_archive(&mut Cursor::new(&arc_noidx)).unwrap();
            assert!(!inspected.has_index);
            assert_eq!(inspected.flags & ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_FLAG_SHARED_DICT);
            assert_eq!(inspected.segments.len(), info_1t.segments.len());
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_noidx), &mut restored, 256 * MIB, 4).unwrap();
            assert_eq!(restored, data);
        }
    }

    #[test]
    fn shared_dict_stays_off_without_lookahead_text_or_memory() {
        let text = shared_vocab_prose(2_400_000, 11);
        let no_dict = |data: &[u8], opts: &ArchiveOptions, what: &str| {
            let (arc, info) = encode_bytes(data, opts);
            assert_eq!(info.flags & ARCHIVE_FLAG_SHARED_DICT, 0, "{what}");
            assert!(info.segments.iter().all(|s| s.flags & SEG_FLAG_SHARED_WRT_DICT == 0));
            assert_ne!(arc[ARCHIVE_HEADER_LEN], RECORD_SHARED_DICT, "{what}");
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&arc), &mut restored, 256 * MIB, 4).unwrap();
            assert_eq!(restored, data, "{what}");
        };
        let single = ArchiveOptions {
            segment_bytes: 4 * MIB,
            ..shared_dict_opts(Tier::Turbo, 6, 4)
        };
        no_dict(&text, &single, "single segment");
        let low_mem = ArchiveOptions {
            max_mem_bytes: 48 * MIB,
            ..shared_dict_opts(Tier::Turbo, 6, 4)
        };
        no_dict(&text, &low_mem, "below 64 MiB");
        no_dict(&text, &shared_dict_opts(Tier::High, 5, 4), "High tier");
        let binary = pseudo_random(2_400_000, 3);
        no_dict(&binary, &shared_dict_opts(Tier::Turbo, 6, 4), "binary");
        no_dict(&binary, &shared_dict_opts(Tier::Balanced, 9, 4), "binary balanced");
    }

    #[test]
    fn shared_dict_record_corruption_is_rejected() {
        let data = shared_vocab_prose(2_400_000, 7);
        let (arc, info) = encode_bytes(&data, &shared_dict_opts(Tier::Turbo, 6, 4));
        assert_ne!(info.flags & ARCHIVE_FLAG_SHARED_DICT, 0);
        let rec_start = ARCHIVE_HEADER_LEN;
        let rec_end = info.segments[0].comp_offset as usize;
        let stored_len = u32::from_le_bytes(arc[rec_start + 10..rec_start + 14].try_into().unwrap());
        assert_eq!(rec_end - rec_start, 1 + SHARED_DICT_HEADER_LEN + stored_len as usize);
        let first_seg_end = info.segments[1].comp_offset as usize;

        let rejects = |bytes: &[u8], what: &str| {
            let mut sink = Vec::new();
            let r = decompress_stream(&mut Cursor::new(bytes), &mut sink, 256 * MIB, 4);
            assert!(r.is_err(), "{what} was accepted");
        };
        let patched = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut a = arc.clone();
            f(&mut a);
            a
        };
        let splice = |parts: &[&[u8]]| parts.concat();
        let flag_off = |a: &mut Vec<u8>| a[6] &= !(ARCHIVE_FLAG_SHARED_DICT as u8);

        rejects(&patched(&flag_off), "record without the archive flag");
        let missing = splice(&[&arc[..rec_start], &arc[rec_end..]]);
        rejects(&missing, "flag without the record");
        let mut missing_unflagged = missing.clone();
        flag_off(&mut missing_unflagged);
        rejects(&missing_unflagged, "segment flag without a dictionary");
        let dup = splice(&[&arc[..rec_end], &arc[rec_start..]]);
        rejects(&dup, "duplicate record");
        let late = splice(&[
            &arc[..rec_start],
            &arc[rec_end..first_seg_end],
            &arc[rec_start..rec_end],
            &arc[first_seg_end..],
        ]);
        rejects(&late, "record after a segment");
        rejects(&patched(&|a| a[rec_start + 1] = 1), "unknown dict id");
        rejects(&patched(&|a| a[rec_start + 2] = 2), "unknown dict kind");
        rejects(&patched(&|a| a[rec_start + 3] = Tier::High as u8), "dict codec tier High");
        rejects(&patched(&|a| a[rec_start + 4] = 0), "dict level 0");
        rejects(&patched(&|a| a[rec_start + 5] |= 0x80), "unknown dict flags");
        rejects(&patched(&|a| a[rec_start + 5] |= SHARED_DICT_FLAG_RAW), "raw flag with coded bytes");
        let oversize = (MAX_SHARED_DICT_BYTES as u32 + 1).to_le_bytes();
        rejects(&patched(&|a| a[rec_start + 6..rec_start + 10].copy_from_slice(&oversize)), "raw_len > 4 MiB");
        rejects(&patched(&|a| a[rec_start + 6..rec_start + 10].fill(0)), "raw_len 0");
        rejects(&patched(&|a| a[rec_start + 10..rec_start + 14].copy_from_slice(&oversize)), "stored_len > 4 MiB");
        rejects(&patched(&|a| a[rec_start + 14] ^= 1), "dict CRC");
        let mid = rec_start + 1 + SHARED_DICT_HEADER_LEN + stored_len as usize / 2;
        rejects(&patched(&|a| a[mid] ^= 0x40), "dict payload bit flip");
        for cut in (rec_start..rec_end + 8).step_by(97) {
            rejects(&arc[..cut], "truncated dictionary record");
        }
        // The dictionary must fit the decoder's memory ceiling.
        let mut sink = Vec::new();
        assert!(decompress_stream(&mut Cursor::new(&arc), &mut sink, 1 << 10, 4).is_err());
        assert!(inspect_archive(&mut Cursor::new(&late)).is_err());
    }

    /// Regression (exp turbo-seg256-decode-plan-reject): a Turbo archive cut every 256 MiB
    /// at `--mem 8000` was refused by its own decoder ("segment exceeds its tier or memory
    /// plan"). Real headers of a small archive, given the lengths of the failing one, must
    /// get a decode plan that admits the segment, and still one bounded by the ceiling.
    #[cfg(feature = "cl")]
    #[test]
    fn turbo_decode_plan_admits_full_256_mib_segments() {
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 9,
            max_mem_bytes: 256 * MIB,
            segment_bytes: 64 << 10,
            threads: 1,
            write_index: true,
            bypass_high_entropy: true,
        };
        let (arc, _) = encode_bytes(&sample_xml(400), &opts);
        let (mut archive_hdr, records) = extract_segment_records(&arc);
        let mut header = records[0].0.clone();
        assert_eq!(header.tier, Tier::Turbo);
        archive_hdr.max_mem_bytes = 8000 * MIB as u64;
        for seg in [128 * MIB, 200 * MIB, MAX_SEGMENT_BYTES] {
            archive_hdr.default_seg_bytes = seg as u32;
            // An untransformed segment, and one a transform shrank by 0.1 %.
            for tlen in [seg, seg - seg / 1000] {
                header.transformed_len = tlen as u32;
                for decode_mem in [8000 * MIB, 600 * MIB, 2 * tlen + 64 * MIB] {
                    let budget = decode_budget_for_segment(&header, &archive_hdr, decode_mem).unwrap();
                    assert!(budget <= decode_mem);
                    let plan = MemoryPlan::compute(budget, tlen, header.desc.kind, header.tier);
                    let at = format!("seg {seg}, tlen {tlen}, decode mem {decode_mem}");
                    assert!(plan.budget.block_or_seg_bytes >= tlen, "{at}: {:?}", plan.budget);
                    assert!(tlen + 10 <= plan.budget.max_bytes, "{at}");
                }
            }
        }
        // A ceiling below the segment itself still refuses it.
        header.transformed_len = MAX_SEGMENT_BYTES as u32;
        let budget = decode_budget_for_segment(&header, &archive_hdr, 300 * MIB).unwrap();
        let plan = MemoryPlan::compute(budget, MAX_SEGMENT_BYTES, header.desc.kind, header.tier);
        assert!(plan.budget.block_or_seg_bytes < MAX_SEGMENT_BYTES);
    }

    /// The reported failure end to end: one full 256 MiB Turbo segment that no transform
    /// shrinks, encoded and decoded under the same 8000 MiB and 16 threads. Holds about
    /// 1.5 GiB; run in release.
    #[cfg(feature = "cl")]
    #[test]
    #[ignore = "codes a 257 MiB input: run in release with --ignored"]
    fn turbo_256_mib_segments_roundtrip_under_the_encoder_ceiling() {
        // 16 symbols in the high half: not text, not high entropy (4 bits per byte).
        let mut data = pseudo_random(MAX_SEGMENT_BYTES + MIB, 0x5EED_0256);
        for b in &mut data {
            *b = 0x80 | (*b & 0x0F);
        }
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 1,
            max_mem_bytes: 8000 * MIB,
            segment_bytes: MAX_SEGMENT_BYTES,
            threads: 16,
            write_index: true,
            bypass_high_entropy: true,
        };
        let (arc, info) = encode_bytes(&data, &opts);
        assert_eq!(info.segments.len(), 2);
        let (_, records) = extract_segment_records(&arc);
        let first = &records[0].0;
        assert_eq!(first.flags & SEG_FLAG_BYPASS_STORE, 0, "the segment must go through cl");
        // The old decode plan granted 261,550,560 bytes to a 256 MiB segment.
        assert!(first.transformed_len > 261_550_560, "transformed to {} bytes", first.transformed_len);
        let mut restored = Vec::new();
        decompress_stream(&mut Cursor::new(&arc), &mut restored, 8000 * MIB, 16).unwrap();
        assert!(restored == data, "round trip");
        verify_stream(&mut Cursor::new(&arc), 8000 * MIB, 16).unwrap();
    }
}
