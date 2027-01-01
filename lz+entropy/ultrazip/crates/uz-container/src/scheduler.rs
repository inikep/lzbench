//! Zero-spin K-segment parallel scheduler for streaming `UZv2` compression and decompression.
//!
//! Parallelism uses `std::thread::scope` with `Mutex` + `Condvar` only (zero busy-wait loops).
//! Segment boundaries and per-worker memory plans are independent of thread count, and outputs
//! are assembled in strict segment order so `1T` and `NT` produce bit-identical archives.

use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Read, Write};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use uz_kernels::crc32::{crc32, crc32_combine};
use uz_kernels::sample::{PICKED_BY, content_picks};
use uz_kernels::{CorePreference, Error, MemoryPlan, Result, SpareThreads, StreamDescriptor, StreamKind, Tier};
#[cfg(feature = "cl")]
use uz_models::cl::turbo_helper_bytes;
use uz_transforms::dag::{
    PwPending, Staged, apply_owned_mt_level, apply_owned_staged, can_derive_doc_events,
    is_biject_record_or_image, plain_descriptor,
};
use uz_transforms::SharedPwDict;
use uz_transforms::repr::biject_v2;
use uz_transforms::repr::tar_repr::{tar_chksum_ok, tar_parse_size};
use uz_transforms::scanner::{ScanResult, byte_histogram, classify_window, histogram_divergence, segment_cut};

use crate::catalog::expect_archive_end;
use crate::format::{
    ARCHIVE_FLAG_HAS_INDEX, ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_HEADER_LEN, DICT_KIND_PRED_WRT,
    MAX_SHARED_DICT_BYTES, RECORD_SHARED_DICT, SEG_FLAG_SHARED_WRT_DICT, SHARED_DICT_FLAG_RAW,
    SHARED_DICT_HEADER_LEN, SharedDictHeader, read_shared_dict_header, shared_dict_record_bytes,
    ArchiveHeader, ArchiveInfo, ArchiveOptions,
    CONTAINER_VERSION, DEFAULT_SEGMENT_BYTES, END_TRAILER_LEN, EndTrailer, FooterIndex, MAX_SEGMENT_BYTES,
    MIN_MAX_MEM_BYTES, RECORD_END, RECORD_SEGMENT, SEG_FLAG_BYPASS_STORE, SEGMENT_HEADER_LEN,
    SegmentHeader, SegmentSummary, encode_footer_index, encode_stream_descriptor,
    footer_index_encoded_len, read_archive_header,
    read_end_trailer, read_exact_checked, read_footer_index_stream, read_segment_header,
    try_alloc_vec, try_reuse_vec, write_archive_header, write_end_trailer, write_segment_record,
};
use crate::pipeline::EndOnPanic;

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
const fn high_transformed_cap(seg_window: usize) -> usize {
    seg_window.saturating_add(seg_window / 64 + (64 << 10))
}

/// Room counted for a raw segment `Vec` cut by `read_next_segment`, which holds its whole window
/// until a worker has classified it. `fill_pending` stops at one byte past the window. The rest is
/// margin, but the plans of High archives, hence their bytes, depend on this count.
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

    /// What `workers` workers leave of `max_mem`.
    fn free(&self, workers: usize, max_mem: usize) -> usize {
        self.total(workers).map_or(0, |used| max_mem.saturating_sub(used))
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

/// High encode worker count for `options` with `worker_budget` and `seg_window`.
#[cfg(feature = "cc")]
fn high_encode_workers_for_window(
    options: &ArchiveOptions,
    worker_budget: usize,
    seg_window: usize,
) -> usize {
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
fn high_encode_workers_for_window(_: &ArchiveOptions, _: usize, _: usize) -> usize {
    1
}

/// Plan budget of High segments for `seg_window`: `worker_budget`, capped so that one worker
/// (the codec within the plan's room, its fixed allocations) and the reader buffer fit
/// `max_mem_bytes` together.
#[cfg(feature = "cc")]
fn high_plan_budget_for_window(
    max_mem_bytes: usize,
    worker_budget: usize,
    seg_window: usize,
) -> usize {
    let side = high_raw_capacity(seg_window)
        .saturating_add(HIGH_MAIN_FIXED)
        .saturating_add(HIGH_WORKER_FIXED);
    match max_mem_bytes.checked_sub(side) {
        Some(cap) if cap < worker_budget && max_segment_window_for_budget(cap) >= seg_window => cap,
        _ => worker_budget,
    }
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
    high_plan_budget_for_window(options.max_mem_bytes, worker_budget, seg_window)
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
// Balanced (`cb`) worker count from the complete memory bound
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

/// Worker count and footprint of a Balanced (`cb`) encode.
#[cfg(feature = "cb")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CbEncodeSchedule {
    workers: usize,
    footprint: HighFootprint,
}

#[cfg(feature = "cb")]
fn cb_encode_schedule(max_workers: usize, max_mem: usize, level: i32, seg_window: usize) -> CbEncodeSchedule {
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
    CbEncodeSchedule {
        workers: footprint.workers(max_workers, max_mem),
        footprint,
    }
}

#[cfg(feature = "cb")]
fn cb_encode_workers_for_window(options: &ArchiveOptions, seg_window: usize, max_mem: usize) -> usize {
    cb_encode_schedule(clamp_workers(options.threads), max_mem, options.level, seg_window).workers
}

#[cfg(not(feature = "cb"))]
fn cb_encode_workers_for_window(_: &ArchiveOptions, _: usize, _: usize) -> usize {
    1
}

/// Whether the structural events of a segment take more memory than its worker has to spare, a
/// sixteenth of a segment. Ordinary text has an event for each document. A crafted descriptor asks for
/// up to 64 MiB of them, for a segment of any length: it must then decode alone.
pub(crate) fn has_many_events(header: &SegmentHeader, segment_bytes: usize) -> bool {
    size_of_val(header.desc.events.as_slice()) > segment_bytes / 16 + (128 << 10)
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
        if header.tier != Tier::Balanced || has_many_events(header, self.footprint.item) {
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
        if header.tier != Tier::High || has_many_events(header, self.footprint.item) {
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

/// Resolved segment window and per-worker budget for [`compress_stream`], clamped under tight
/// `--mem` so oversized segments stream across smaller compressed segments instead of silently
/// falling back to uncompressed raw storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentWindowPlan {
    /// Effective raw segment window used for cutting input segments and recorded in
    /// [`ArchiveHeader::default_seg_bytes`].
    pub seg_window: usize,
    /// Deterministic per-worker memory budget passed to [`MemoryPlan::compute`].
    pub worker_budget: usize,
    /// Highest coding level (`1..=options.level`) guaranteed to satisfy both encode and decode
    /// codec bounds for a full `seg_window` segment, or `0` if `options.max_mem_bytes` is below
    /// the tier's minimum model floor.
    pub effective_level: i32,
    /// `true` when `--mem` forced `seg_window` below `options.segment_bytes`.
    pub clamped: bool,
}

/// Conservative upper bound on the transformed length of a `seg_window`-byte raw segment when
/// sizing segment windows against codec `fits` / `decode_fits` limits.
///
/// Reserves 1.56% (`seg_window / 64`, matching CLI BWT headroom) plus up to 4 KiB for fixed
/// transform headers (measured max on reference corpora is 611 bytes).
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
const fn clamped_transformed_len(seg_window: usize) -> usize {
    seg_window
        .saturating_add(seg_window / 64)
        .saturating_add(if seg_window < 4096 { seg_window } else { 4096 })
}

/// Decoder worker budget for a segment in an archive whose header records `max_mem_bytes` and
/// `default_seg_bytes == seg_window`, decoded under the same `max_mem_bytes` ceiling.
///
/// Mirrors [`decode_budget_for_segment`] verbatim so any archive clamped by the encoder is
/// decodable under the same `--mem` by both this binary and legacy decoders.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn decode_budget_for_window(
    tier: Tier,
    level: i32,
    max_mem_bytes: usize,
    seg_window: usize,
    transformed_len: usize,
) -> usize {
    let enc_max_mem = max_mem_bytes.max(MIN_MAX_MEM_BYTES);
    #[cfg(feature = "cl")]
    if tier == Tier::Turbo {
        return uz_models::cl::decode_worker_bytes(seg_window, transformed_len).min(max_mem_bytes);
    }
    let _ = transformed_len;
    let enc_worker = worker_budget_for_tier(tier, level, enc_max_mem, seg_window);
    if is_cm_tier(tier) {
        enc_worker
    } else {
        enc_worker.min(max_mem_bytes)
    }
}

/// Highest coding level in `1..=max_level` that satisfies [`uz_models::traits::tier_encode_fits`]
/// for a `len`-byte transformed segment under `enc_budget`, or `0` if none fits.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn selected_encode_level(tier: Tier, max_level: i32, enc_budget: usize, len: usize) -> i32 {
    let plan = MemoryPlan::compute(enc_budget, len, StreamKind::Generic, tier);
    (1..=max_level.clamp(1, 9))
        .rev()
        .find(|&l| uz_models::traits::tier_encode_fits(&plan, len, l))
        .unwrap_or(0)
}

/// Finds the largest segment window `w <= max_w` that fits `target_level` on both encode and
/// decode under `options.max_mem_bytes`, returning `(w, enc_budget)`.
///
/// Uses monotone binary search inside a fixed-point loop over `worker_budget_for_tier(..., w)`
/// so non-monotonic tiers (e.g. Balanced L8-9 where `18 * w` crosses `64 MiB` and `max_mem`)
/// still find the exact global maximum valid window.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn find_clamped_window_mode(
    options: &ArchiveOptions,
    max_w: usize,
    init_raw_budget: usize,
    target_level: i32,
    strict_high_side: bool,
) -> Option<(usize, usize)> {
    let tier = options.tier;
    let max_mem = options.max_mem_bytes;
    let req_level = options.level;

    let enc_budget_for = |raw_budget: usize, w: usize| -> usize {
        #[cfg(feature = "cc")]
        if tier == Tier::High {
            if strict_high_side {
                let side = high_raw_capacity(w)
                    .saturating_add(HIGH_MAIN_FIXED)
                    .saturating_add(HIGH_WORKER_FIXED);
                return raw_budget.min(max_mem.saturating_sub(side));
            }
            return raw_budget;
        }
        let _ = (w, strict_high_side);
        raw_budget
    };

    let enc_fits_fixed = |raw_budget: usize, w: usize| -> bool {
        let enc_budget = enc_budget_for(raw_budget, w);
        if w > max_segment_window_for_budget(enc_budget) {
            return false;
        }
        let len = clamped_transformed_len(w);
        let enc_plan = MemoryPlan::compute(enc_budget, len, StreamKind::Generic, tier);
        uz_models::traits::tier_encode_fits(&enc_plan, len, target_level)
    };

    let mut raw_budget = init_raw_budget;
    let mut hi = max_w;
    for _ in 0..32 {
        if hi == 0 || !enc_fits_fixed(raw_budget, 1) {
            return None;
        }
        let mut lo = 1usize;
        let mut cur_hi = hi;
        while lo < cur_hi {
            let mid = lo + (cur_hi - lo).div_ceil(2);
            if enc_fits_fixed(raw_budget, mid) {
                lo = mid;
            } else {
                cur_hi = mid - 1;
            }
        }
        let w = lo;
        let next_raw_budget = worker_budget_for_tier(tier, req_level, max_mem, w);
        let eff_raw_budget = next_raw_budget.min(raw_budget);
        let enc_budget = enc_budget_for(eff_raw_budget, w);
        let len = clamped_transformed_len(w);
        let dec_budget = decode_budget_for_window(tier, req_level, max_mem, w, len);
        let actual_level = selected_encode_level(tier, req_level, enc_budget, len);
        let dec_plan = MemoryPlan::compute(dec_budget, len, StreamKind::Generic, tier);
        if w <= max_segment_window_for_budget(enc_budget)
            && actual_level >= target_level
            && uz_models::traits::tier_decode_fits(&dec_plan, len, actual_level)
        {
            return Some((w, enc_budget));
        }
        if next_raw_budget < raw_budget {
            raw_budget = next_raw_budget;
            hi = w;
        } else if dec_budget < raw_budget {
            raw_budget = dec_budget;
            hi = w;
        } else {
            return None;
        }
    }
    None
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn find_clamped_window(
    options: &ArchiveOptions,
    max_w: usize,
    init_raw_budget: usize,
    target_level: i32,
) -> Option<(usize, usize)> {
    if options.tier == Tier::High
        && let Some(found) = find_clamped_window_mode(options, max_w, init_raw_budget, target_level, true)
    {
        return Some(found);
    }
    find_clamped_window_mode(options, max_w, init_raw_budget, target_level, false)
}

/// Computes the deterministic segment window and per-worker budget for `options`.
///
/// At roomy/default `--mem` (whenever the un-clamped window already satisfies the tier codec's
/// encode and decode bounds at some level `1..=options.level`), this returns the exact legacy
/// `(seg_window, worker_budget)` unchanged. Under tight `--mem` where an oversized window would
/// fail every level and silently fall back to raw storage (or fail decode under the same `--mem`),
/// it clamps the window to the largest size that fits the highest viable level `options.level..=1`
/// on both encode and decode.
pub fn segment_window_plan(options: &ArchiveOptions) -> SegmentWindowPlan {
    let options = &options.resolved();
    let base_raw_budget = worker_budget_for_tier(
        options.tier,
        options.level,
        options.max_mem_bytes,
        options.segment_bytes,
    );
    // Whatever the thread count or build features, so archives stay identical.
    let base_budget = if options.tier == Tier::High {
        high_plan_budget(options, base_raw_budget)
    } else {
        base_raw_budget
    };
    let base_window = options
        .segment_bytes
        .min(max_segment_window_for_budget(base_budget));
    let clamped_by_budget = base_window < options.segment_bytes;

    #[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
    if ensure_tier_enabled(options.tier).is_ok() && base_window > 0 {
        let check_len = clamped_transformed_len(base_window);
        let l_enc = selected_encode_level(options.tier, options.level, base_budget, check_len);
        if l_enc > 0 {
            let dec_budget = decode_budget_for_window(
                options.tier,
                options.level,
                options.max_mem_bytes,
                base_window,
                check_len,
            );
            let dec_plan = MemoryPlan::compute(dec_budget, check_len, StreamKind::Generic, options.tier);
            if uz_models::traits::tier_decode_fits(&dec_plan, check_len, l_enc) {
                return SegmentWindowPlan {
                    seg_window: base_window,
                    worker_budget: base_budget,
                    effective_level: l_enc,
                    clamped: clamped_by_budget,
                };
            }
        }

        for target_level in (1..=options.level.clamp(1, 9)).rev() {
            if let Some((seg_window, worker_budget)) =
                find_clamped_window(options, base_window, base_raw_budget, target_level)
            {
                return SegmentWindowPlan {
                    seg_window,
                    worker_budget,
                    effective_level: target_level,
                    clamped: seg_window < options.segment_bytes,
                };
            }
        }

        return SegmentWindowPlan {
            seg_window: base_window,
            worker_budget: base_budget,
            effective_level: 0,
            clamped: clamped_by_budget,
        };
    }

    SegmentWindowPlan {
        seg_window: base_window,
        worker_budget: base_budget,
        effective_level: options.level.clamp(1, 9),
        clamped: clamped_by_budget,
    }
}

/// Computes `(active_workers, worker_budget, max_in_flight)` bounded by `max_mem_bytes`, without
/// the segments of [`reorder_room`].
fn encode_schedule(options: &ArchiveOptions) -> (usize, usize, usize) {
    let window_plan = segment_window_plan(options);
    let worker_budget = window_plan.worker_budget;
    let seg_window = window_plan.seg_window;
    let active_workers = if options.tier == Tier::Hutter1T || !cfg!(feature = "multi-thread") {
        1
    } else if cfg!(feature = "cc") && options.tier == Tier::High {
        // High keeps `worker_budget` for its plans (profiles, archive bytes) and takes its
        // worker count from the complete bound of what those plans may select.
        high_encode_workers_for_window(options, worker_budget, seg_window)
    } else if cfg!(feature = "cb") && options.tier == Tier::Balanced {
        // Balanced keeps `worker_budget` for `MemoryPlan` (archive bytes) and derives its
        // worker count from the complete codec + transform footprint.
        cb_encode_workers_for_window(options, seg_window, options.max_mem_bytes)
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

/// Segments that may wait behind a slower one while the workers go on, paid from memory nobody
/// uses: one for each worker at most. Nobody waits for a lone worker.
fn reorder_room(free: usize, workers: usize, seg_window: usize) -> usize {
    if workers <= 1 || seg_window == 0 {
        return 0;
    }
    (free / high_transformed_cap(seg_window)).min(workers)
}

/// Turbo segments that may wait behind a slower one at most when extracting. With many workers the
/// thread that writes them is the limit, and more would only take memory
/// (exp hw-wider-reorder-window).
const TURBO_DECODE_ROOM: usize = 8;

/// Without the Turbo codec there is no helper to make room for.
#[cfg(not(feature = "cl"))]
fn turbo_helper_bytes(_: i32, _: usize) -> Option<usize> {
    None
}

/// Memory under the ceiling that the workers of a Turbo archive (levels 6..=9) leave to the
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

    /// [`HelperMemory::of_turbo`] without the memory of the segments that may wait behind a slower
    /// one, and how many they are. They only get what a helper of `helper` bytes for each worker
    /// leaves.
    fn with_reorder_room(
        max_mem: usize,
        workers: usize,
        slots: usize,
        worker_budget: usize,
        seg_window: usize,
        waiting: usize,
        helper: usize,
    ) -> (Self, usize) {
        let mut mem = Self::of_turbo(max_mem, workers, slots, worker_budget, seg_window, waiting);
        // With a slot to spare, every segment left has a worker.
        let free = if workers < slots { 0 } else { mem.slack.saturating_sub(workers.saturating_mul(helper)) };
        let extra = reorder_room(free, workers, seg_window);
        mem.slack -= extra * high_transformed_cap(seg_window);
        (mem, extra)
    }
}

/// Helper threads that make up for one Turbo worker: each makes its segment 1.25 to 1.38 times as
/// fast (exp cl-mt-event-helper-pool).
const HELPERS_FOR_A_WORKER: usize = 4;

/// Whether a long Turbo archive (levels 6..=9) is coded faster with one worker less than the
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
    let Some(helper_bytes) = turbo_helper_bytes(options.level, seg_window) else { return false };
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

/// Bounded LIFO pool of segment-sized buffers kept warm to avoid per-segment page faults.
pub(crate) struct BufPool {
    bufs: Vec<Vec<u8>>,
    max_len: usize,
    max_cap: usize,
}

impl BufPool {
    pub(crate) fn new(max_len: usize, max_cap: usize) -> Self {
        Self {
            bufs: Vec::new(),
            max_len,
            max_cap,
        }
    }

    pub(crate) fn pop(&mut self) -> Option<Vec<u8>> {
        self.bufs.pop()
    }

    pub(crate) fn push(&mut self, buf: Vec<u8>) {
        if buf.capacity() > 0 && buf.capacity() <= self.max_cap && self.bufs.len() < self.max_len {
            self.bufs.push(buf);
        }
    }
}

/// Computes `(payload_pool_cap, out_pool_cap)` for Turbo decode within `pool_mem`.
pub(crate) fn decode_pool_caps(
    active_workers: usize,
    pool_mem: usize,
    recycle_cap: usize,
) -> (usize, usize) {
    let unit = recycle_cap.max(1);
    if active_workers <= 1 {
        if pool_mem >= unit.saturating_mul(3) {
            return (1, 2);
        } else if pool_mem >= unit.saturating_mul(2) {
            return (0, 1);
        } else {
            return (0, 0);
        }
    }
    let in_flight = active_workers
        .saturating_mul(2)
        .saturating_add(2)
        .saturating_mul(unit)
        .saturating_add(active_workers.saturating_mul(2 << 20));
    let slack = pool_mem.saturating_sub(in_flight);
    let total_slots = slack / unit;
    let payload_cap = active_workers.min(total_slots / 3);
    if total_slots >= 2 && payload_cap == 0 {
        return (0, total_slots.min(active_workers));
    }
    let out_cap = active_workers
        .saturating_mul(2)
        .min(total_slots.saturating_sub(payload_cap));
    (payload_cap, out_cap)
}

/// Per-worker Turbo decode scratch (lazily initialized only on Turbo).
#[cfg(feature = "cl")]
#[derive(Default)]
pub(crate) struct DecodeScratch {
    cl: Option<uz_models::cl::ClDecodeScratch>,
}

#[cfg(feature = "cl")]
impl DecodeScratch {
    pub(crate) fn new() -> Self {
        Self { cl: None }
    }

    pub(crate) fn cl(&mut self) -> &mut uz_models::cl::ClDecodeScratch {
        self.cl.get_or_insert_with(uz_models::cl::ClDecodeScratch::new)
    }
}

#[cfg(not(feature = "cl"))]
#[derive(Default)]
pub(crate) struct DecodeScratch;

#[cfg(not(feature = "cl"))]
impl DecodeScratch {
    pub(crate) fn new() -> Self {
        Self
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
///
/// The input is read straight into the room of `buf`. A full buffer grows only once more input
/// has come, which a short read outside of it shows.
fn fill_pending<R: Read>(reader: &mut R, buf: &mut Vec<u8>, target: usize) -> Result<bool> {
    let mut probe = [0u8; 4096];
    while buf.len() < target {
        let left = target - buf.len();
        let room = left.min(buf.capacity() - buf.len());
        if room > 0 {
            // Never reallocates: `take` ends at the room. Retries interrupted reads, and keeps
            // what came before an error.
            if reader.by_ref().take(room as u64).read_to_end(buf)? < room {
                return Ok(true);
            }
            continue;
        }
        match reader.read(&mut probe[..left.min(4096)]) {
            Ok(0) => return Ok(true),
            Ok(n) => {
                // Doubles, but ends at the target: a budget counts one window for a segment.
                let double = buf.len().max(64 << 10);
                buf.reserve_exact(if double < left / 2 { double } else { left });
                buf.extend_from_slice(&probe[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(false)
}

/// A raw segment on its way to the worker that classifies and codes it.
struct CutSegment {
    /// The segment, then the rest of the window it was cut from. That rest takes no memory of
    /// its own: the buffer was filled with the window and keeps its capacity when cut.
    bytes: Vec<u8>,
    /// Length of the segment.
    cut: usize,
    /// Length of the window, unless the input ends before. A cut may be one byte past it.
    window: usize,
    /// The content set where it starts or ends (`content_cuts`).
    by_content: bool,
}

impl CutSegment {
    /// Classifies the window, then leaves only the segment in the buffer.
    ///
    /// Returns `(raw, scan, deferred_bypass)`. When a content-cut segment classifies as high
    /// entropy, `scan` is downgraded to `StreamKind::Generic` so transforms and the codec still
    /// get a chance to compress near-noise members (e.g. Parquet), while `deferred_bypass`
    /// remembers that direct `SEG_FLAG_BYPASS_STORE` fallback should restore `HighEntropyRaw`
    /// if coding fails to shrink the segment on the wire.
    ///
    /// Balanced and High are too slow to try that on a member that is even to the last millibit,
    /// like an encrypted one: it keeps its upfront bypass, for its TAR header is all there is to win.
    fn classify_for_encode(self, tier: Tier) -> (Vec<u8>, ScanResult, bool) {
        let Self { mut bytes, cut, window, by_content } = self;
        let mut scan = classify_window(&bytes[..bytes.len().min(window)], cut);
        let only_noise = tier != Tier::Turbo
            && scan.entropy_millibits >= 8000
            && next_tar_header(&bytes, 0).is_some_and(|(_, next)| next >= cut);
        let deferred_bypass = by_content && scan.is_high_entropy && !only_noise;
        if deferred_bypass {
            // The bypass is for whole windows of noise. A member that only comes close, like a
            // Parquet file, was coded with what is around it, and still is on its own.
            scan.kind = StreamKind::Generic;
            scan.is_high_entropy = false;
        }
        bytes.truncate(cut);
        (bytes, scan, deferred_bypass)
    }

    #[cfg(test)]
    fn classify(self) -> (Vec<u8>, ScanResult) {
        let (bytes, scan, _) = self.classify_for_encode(Tier::Turbo);
        (bytes, scan)
    }
}

/// Input read and not cut yet.
#[derive(Default)]
struct Pending {
    bytes: Vec<u8>,
    /// Bytes at the front of `bytes` that are cut already.
    start: usize,
    /// Lengths of the next segments, where the content sets them.
    cuts: VecDeque<usize>,
    /// The last segment ended at such a cut.
    after_cut: bool,
    /// Also cut where `content_cuts` says.
    cut_rule: Option<CutRule>,
    /// Distance from the front of `bytes` to the next TAR header, which may not be read yet. `None`
    /// when the input is no TAR, or behind its last member.
    header: Option<usize>,
}

impl Pending {
    fn is_empty(&self) -> bool {
        self.start == self.bytes.len()
    }
}

/// Reads and cuts the next natural segment from `reader`, carrying trailing bytes in `pending`.
/// The buffer of the next window is one of `bufs`, if there is any.
fn read_next_segment<R: Read>(
    reader: &mut R,
    pending: &mut Pending,
    eof: &mut bool,
    seg_window: usize,
    bufs: &mut Vec<Vec<u8>>,
) -> Result<Option<CutSegment>> {
    if pending.cuts.is_empty() {
        if pending.start > 0 {
            pending.header = tar_header_from(&pending.bytes, pending.header, pending.start);
            pending.bytes.drain(..pending.start);
            pending.start = 0;
        }
        if !*eof {
            // Read one byte past `seg_window` so `</page>\n` ending at `seg_window` can be detected.
            let target = seg_window.saturating_add(1);
            *eof = fill_pending(reader, &mut pending.bytes, target)?;
        }
        if let Some(rule) = pending.cut_rule {
            pending.cuts = content_cuts(&pending.bytes[..pending.bytes.len().min(seg_window)], pending.header, rule);
        }
    }
    if let Some(cut) = pending.cuts.pop_front() {
        let bytes = pending.bytes[pending.start..][..cut].to_vec();
        pending.start += cut;
        pending.after_cut = true;
        return Ok(Some(CutSegment { bytes, cut, window: cut, by_content: true }));
    }
    let by_content = std::mem::take(&mut pending.after_cut);
    let header = &mut pending.header;
    let pending = &mut pending.bytes;
    if pending.is_empty() {
        return Ok(None);
    }
    let cut = segment_cut(pending, seg_window).max(1).min(pending.len());
    *header = tar_header_from(pending, *header, cut);
    // Copied, not split off: the classification still needs these bytes behind the segment.
    let mut carry = take_largest(bufs);
    carry.extend_from_slice(&pending[cut..]);
    Ok(Some(CutSegment {
        bytes: std::mem::replace(pending, carry),
        cut,
        window: seg_window,
        by_content,
    }))
}

/// Buffers a [`StreamScratch`] keeps at most: the segments of the longest lookahead
/// ([`shared_dict_lookahead`]) and the window being read.
const SCRATCH_BUFS: usize = 5;

/// Takes the largest buffer out of `bufs`, emptied, or a new one.
fn take_largest(bufs: &mut Vec<Vec<u8>>) -> Vec<u8> {
    let largest = (0..bufs.len()).max_by_key(|&i| bufs[i].capacity());
    let mut buf = largest.map(|i| bufs.swap_remove(i)).unwrap_or_default();
    buf.clear();
    buf
}

/// Buffers and codec tables that a caller keeps from one stream to the next, for
/// [`compress_stream_reusing`] and [`decompress_slice`]. It serves streams of any tier, level and
/// segment length, and never changes a byte of them.
///
/// Segment buffers serve every tier. Codec tables are kept for Turbo only: the other tiers and the
/// stream transforms allocate theirs for each segment. What a scratch holds comes on top of the
/// memory ceiling of a stream.
#[derive(Default)]
pub struct StreamScratch {
    #[cfg(feature = "cl")]
    cl_enc: uz_models::cl::ClEncodeScratch,
    dec: DecodeScratch,
    bufs: Vec<Vec<u8>>,
    #[cfg(feature = "cl")]
    payload: Vec<u8>,
}

impl StreamScratch {
    /// An empty scratch: it takes no memory before its first stream.
    pub fn new() -> Self {
        Self::default()
    }

    fn recycle(&mut self, buf: Vec<u8>) {
        if buf.capacity() > 0 && self.bufs.len() < SCRATCH_BUFS {
            self.bufs.push(buf);
        }
    }

    /// Keeps the payload of a written segment, unless the next one cannot use it.
    fn keep_payload(&mut self, seg: EncodedSegment) {
        if seg.header.flags & SEG_FLAG_BYPASS_STORE != 0 {
            // The buffer the segment was read into.
            self.recycle(seg.payload);
            return;
        }
        #[cfg(feature = "cl")]
        if seg.header.tier == Tier::Turbo {
            self.payload = seg.payload;
        }
    }
}

/// Smallest TAR member that may get a segment of its own.
const CUT_MEMBER: usize = 2 << 20;
/// Minimum length of any content-driven sub-segment produced inside `compress_with`.
pub(crate) const CONTENT_CUT_MIN_BYTES: usize = CUT_MEMBER;
/// A segment ends before a member when less than one byte in this many repeats what comes before.
/// More often than that, matches between the two save more than a transform and tables for each
/// (exp cl-l58-pareto-respacing: `mozilla` is 1.7 % larger when cut at one in 33).
const CUT_REPEATS: usize = 100;

/// Smallest [`histogram_divergence`] of two members, or of one and those before it, that get a
/// segment each at Balanced and at High. BWT and the context models learn from what is alike in two
/// members, also where they repeat no string of it: High codes two sources, logs or JSON files up to
/// 3 % larger apart, all below 0.25 (exp uz-106-content-cuts-bh).
const CUT_DIVERGENCE_BALANCED: f32 = 0.1;
const CUT_DIVERGENCE_HIGH: f32 = 0.25;
/// The same where the first of the two began in an earlier window. The cut then makes a segment more
/// of the same input, and the rest of a member is a small sample of it.
const CUT_DIVERGENCE_MID_MEMBER: f32 = 0.28;

/// When [`content_cuts`] cuts before a large member that repeats little of what comes before.
#[derive(Clone, Copy)]
enum CutRule {
    /// Always, but only in a window that begins at a TAR header.
    Unrelated,
    /// When their bytes are also distributed differently, by this much or more.
    Divergent(f32),
}

impl CutRule {
    fn for_options(options: &ArchiveOptions) -> Option<Self> {
        match options.tier {
            Tier::Turbo if options.level >= 3 => Some(Self::Unrelated),
            Tier::Balanced => Some(Self::Divergent(CUT_DIVERGENCE_BALANCED)),
            Tier::High => Some(Self::Divergent(CUT_DIVERGENCE_HIGH)),
            _ => None,
        }
    }
}

/// The size of the member whose TAR header is at `at`, and where the next header is, which may be
/// past the end of `data`.
fn next_tar_header(data: &[u8], at: usize) -> Option<(usize, usize)> {
    let header = data.get(at..).filter(|rest| rest.len() >= 512 && tar_chksum_ok(rest))?;
    let size = usize::try_from(tar_parse_size(header)?).ok()?;
    let next = size.checked_next_multiple_of(512)?.checked_add(at + 512)?;
    Some((size, next))
}

/// Follows the TAR headers from the one at `header` to the first that is not before `from`, and
/// returns its distance from there.
fn tar_header_from(data: &[u8], header: Option<usize>, from: usize) -> Option<usize> {
    let mut at = header?;
    while at < from {
        (_, at) = next_tar_header(data, at)?;
    }
    Some(at - from)
}

/// Where a TAR goes from one large member to an unrelated one: the lengths of the segments that end
/// there. Its first header in `data` is at `header`, behind the rest of a member that began earlier.
///
/// A segment has one transform, one kind and one set of tables to start from. Text behind a table
/// or a program goes without its own, unless a segment starts with it. Members that share content
/// stay together, for the matches between them.
fn content_cuts(data: &[u8], header: Option<usize>, rule: CutRule) -> VecDeque<usize> {
    let mut cuts = VecDeque::new();
    let first_header = match rule {
        CutRule::Unrelated => Some(0),
        CutRule::Divergent(_) => header,
    };
    let Some(first_header) = first_header else { return cuts };
    // Small members belong to the large one before them, the first ones to the one behind. The rest
    // of an earlier member counts as a large one.
    let mut starts: Vec<usize> = if first_header > 0 { vec![0] } else { Vec::new() };
    let mut at = first_header;
    while let Some((size, next)) = next_tar_header(data, at) {
        if size >= CUT_MEMBER {
            starts.push(if starts.is_empty() { 0 } else { at });
        }
        at = next;
    }
    if starts.len() < 2 {
        return cuts;
    }
    let repeats = member_repeats(data, &starts);
    let bytes_of = |member: usize| {
        let end = starts.get(member + 1).copied().unwrap_or(data.len());
        &data[starts[member]..end]
    };
    let mut first = 0;
    // The bytes since the last cut.
    let mut before = [0; 256];
    for member in 1..starts.len() {
        // What it takes from members of earlier segments is lost already.
        let repeated: usize = (first..member).map(|from| repeats[from * starts.len() + member]).sum();
        let mut cut = repeated < bytes_of(member).len() / CUT_REPEATS;
        if let CutRule::Divergent(least) = rule {
            let [last, here] = [member - 1, member].map(|member| byte_histogram(bytes_of(member)));
            before.iter_mut().zip(last).for_each(|(sum, n)| *sum += n);
            let divergence = histogram_divergence(&before, &here);
            cut &= if first == 0 && first_header > 0 {
                let kinds = [&data[..starts[member]], bytes_of(member)].map(|part| classify_window(part, part.len()).kind);
                // Two texts of a kind get the same transform either way.
                let same_text = kinds[0] == kinds[1]
                    && matches!(kinds[0], StreamKind::Text | StreamKind::Markup | StreamKind::StructuredTable);
                divergence >= CUT_DIVERGENCE_MID_MEMBER && !same_text
            } else {
                divergence >= least
            };
            if cut {
                before = [0; 256];
            }
        }
        if cut {
            cuts.push_back(starts[member] - starts[first]);
            first = member;
        }
    }
    cuts
}

/// How many bytes of each part of `data` were last seen in each part before it, from a sample.
/// Parts begin at `starts`, the first one at 0. The entry of what part `to` repeats of part `from`
/// is at `from * starts.len() + to`.
///
/// The content picks the samples, so that both copies of a string are in or out. Takes 1 MiB for
/// a moment.
fn member_repeats(data: &[u8], starts: &[usize]) -> Vec<usize> {
    /// Bytes of a string that count as repeated, the first eight of which pick it.
    const LEN: usize = 12;
    const SLOT_BITS: u32 = 17;
    const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
    let parts = starts.len();
    let mut repeats = vec![0; parts * parts];
    // One string in `1 << rate`, about as many as there are slots.
    let rate = data.len().max(1).ilog2().saturating_sub(SLOT_BITS).max(6);
    // A tag, and the part that had the string last.
    let mut seen = vec![(0u32, 0u32); 1 << SLOT_BITS];
    let mut part = 0;
    let whole = data.len().saturating_sub(LEN - PICKED_BY);
    content_picks(&data[..whole], rate, |at| {
        let le64 = |at: usize| data[at..].first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes));
        let [head, tail] = [at, at + LEN - 8].map(le64);
        while starts.get(part + 1).is_some_and(|&next| next <= at) {
            part += 1;
        }
        let hash = (head.rotate_left(29) ^ tail).wrapping_mul(MUL);
        let slot = &mut seen[(hash >> (64 - SLOT_BITS)) as usize];
        let tag = hash as u32 | 1;
        if slot.0 == tag {
            repeats[slot.1 as usize * parts + part] += 1 << rate;
        }
        *slot = (tag, part as u32);
    });
    repeats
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

/// Encodes `data` into a codec payload under `plan` without consuming `data`.
#[allow(clippy::too_many_arguments)]
fn encode_candidate_payload(
    data: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    options: &ArchiveOptions,
    spare: &SpareThreads,
    gate: Option<&HighGate>,
    scratch: Option<&mut StreamScratch>,
) -> Result<Vec<u8>> {
    // The plan (hence the profile) never depends on the gate: only when the segment runs does.
    let _running = gate.map(|g| g.enter(data.len()));
    match scratch {
        #[cfg(feature = "cl")]
        Some(scratch) if options.tier == Tier::Turbo => {
            let mut payload = std::mem::take(&mut scratch.payload);
            uz_models::encode_cl_into(data, plan, options.level, spare, &mut payload, &mut scratch.cl_enc)?;
            Ok(payload)
        }
        _ => encode_tier_payload(data, desc, plan, options.level, spare),
    }
}

/// Minimum segment length eligible for post-coding `SEG_FLAG_BYPASS_STORE` fallback
/// (matches the scanner's 4 KiB `MIN_ENTROPY_INPUT` threshold, keeping tiny segments unchanged).
const MIN_BYPASS_FALLBACK_BYTES: usize = 4096;

/// Serialized byte length of a minimal `StreamDescriptor::generic(_)` (`kind`, `repr_id`, `opt_flags`).
const GENERIC_DESC_LEN: usize = 3;

/// True when a coded segment's wire bytes (`desc + payload`) are no smaller than a direct
/// `SEG_FLAG_BYPASS_STORE` record (`GENERIC_DESC_LEN + orig_len`).
fn coded_no_smaller_than_bypass(
    desc: &StreamDescriptor,
    payload_len: usize,
    orig_len: usize,
) -> Result<bool> {
    if payload_len >= orig_len {
        return Ok(true);
    }
    let has_opt_fields = desc.record_stride.is_some()
        || desc.image_width.is_some()
        || desc.image_bpp.is_some()
        || !desc.events.is_empty();
    if !has_opt_fields {
        return Ok(false);
    }
    let desc_len = encode_stream_descriptor(desc)?.len();
    Ok(desc_len.saturating_add(payload_len) >= GENERIC_DESC_LEN.saturating_add(orig_len))
}

/// Builds a direct `SEG_FLAG_BYPASS_STORE` record for `raw` with a minimal generic descriptor.
fn bypass_raw_segment(
    raw: Vec<u8>,
    kind: StreamKind,
    origin: SegmentOrigin,
    options: &ArchiveOptions,
) -> EncodedSegment {
    let header = SegmentHeader {
        orig_len: origin.orig_len,
        transformed_len: origin.orig_len,
        stored_len: origin.orig_len,
        orig_crc32: origin.orig_crc32,
        tier: options.tier,
        level: options.level as i8,
        flags: SEG_FLAG_BYPASS_STORE,
        desc: StreamDescriptor::generic(kind),
    };
    EncodedSegment {
        header,
        payload: raw,
    }
}

/// Codes one candidate representation under the worker's memory plan, releasing `data` before
/// trimming any excess payload capacity.
///
/// When `options.bypass_high_entropy` is enabled and an eligible segment (`deferred_bypass` or
/// `orig_len >= MIN_BYPASS_FALLBACK_BYTES`) ends up no smaller on the wire than a direct
/// `SEG_FLAG_BYPASS_STORE` record, emits `SEG_FLAG_BYPASS_STORE` instead so incompressible
/// segments avoid codec/header overhead and use the direct-CRC decode fast path.
#[allow(clippy::too_many_arguments)]
fn code_segment_once(
    data: Vec<u8>,
    mut desc: StreamDescriptor,
    flags: u8,
    origin: SegmentOrigin,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    gate: Option<&HighGate>,
    mut scratch: Option<&mut StreamScratch>,
    deferred_bypass: bool,
) -> Result<EncodedSegment> {
    let transformed_len = u32::try_from(data.len())
        .map_err(|_| Error::InvalidInput("transformed segment exceeds u32::MAX".into()))?;
    if is_cm_tier(options.tier) && can_derive_doc_events(&data, &desc) {
        // The model finds these documents in the bytes. This also frees the list before it runs.
        desc.events = Vec::new();
        desc.derived_doc_events = true;
    }
    let plan = MemoryPlan::compute(worker_budget, data.len(), desc.kind, options.tier);
    #[cfg_attr(not(feature = "cl"), allow(unused_mut))]
    let mut payload = encode_candidate_payload(
        &data,
        &desc,
        &plan,
        options,
        spare,
        gate,
        scratch.as_deref_mut(),
    )?;

    let orig_len = origin.orig_len as usize;
    let bypass_eligible = options.bypass_high_entropy
        && (deferred_bypass || orig_len >= MIN_BYPASS_FALLBACK_BYTES);
    if bypass_eligible && coded_no_smaller_than_bypass(&desc, payload.len(), orig_len)? {
        let raw = if desc.repr_id == uz_transforms::repr::REPR_NONE
            && flags == 0
            && data.len() == orig_len
        {
            debug_assert_eq!(crc32(&data), origin.orig_crc32);
            Some(data)
        } else {
            let undo_dict = if (flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
                dict
            } else {
                None
            };
            uz_transforms::undo_owned_shared_bounded(data, &desc, undo_dict, orig_len)
                .ok()
                .filter(|r| r.len() == orig_len && crc32(r) == origin.orig_crc32)
        };
        if let Some(raw) = raw {
            // Return the reusable Turbo payload buffer to `scratch` so the next coded segment
            // avoids reallocating it; `raw` is recycled by `StreamScratch::keep_payload`.
            #[cfg(feature = "cl")]
            if let Some(scratch) = scratch
                && options.tier == Tier::Turbo
            {
                scratch.payload = payload;
            }
            let bypass_kind = if deferred_bypass {
                StreamKind::HighEntropyRaw
            } else {
                desc.kind
            };
            return Ok(bypass_raw_segment(raw, bypass_kind, origin, options));
        }
        #[cfg(feature = "cl")]
        if scratch.is_none() && options.tier == Tier::Turbo {
            uz_models::trim_payload(&mut payload, plan.budget.max_bytes);
        }
    } else {
        match scratch {
            Some(scratch) => scratch.recycle(data),
            None => {
                drop(data);
                // Turbo reserves room for its worst case. Beside a large segment the plan may not hold a
                // trimmed copy too; now it does, and the payload may wait for its turn to be written.
                #[cfg(feature = "cl")]
                if options.tier == Tier::Turbo {
                    uz_models::trim_payload(&mut payload, plan.budget.max_bytes);
                }
            }
        }
    }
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

/// Total wire length of an encoded segment record (`RECORD_SEGMENT` + fixed header + descriptor + payload).
fn segment_wire_len(seg: &EncodedSegment) -> Result<usize> {
    let desc_len = encode_stream_descriptor(&seg.header.desc)?.len();
    Ok((1 + SEGMENT_HEADER_LEN)
        .saturating_add(desc_len)
        .saturating_add(seg.payload.len()))
}

/// The samples that are enough to code only the predicted bytes: those with a price below so many
/// twentieths of the plain ones ([`uz_transforms::repr::clear_prediction_gain`]). That is an estimate:
/// the slower levels have the time to make sure, and always code the plain bytes as well.
fn clear_prediction(tier: Tier, level: i32) -> Option<u8> {
    match (tier, level) {
        (Tier::Turbo, 3..=5) => Some(18),
        // Smooth images may take less without their prediction here: a tenth less for a part of an
        // MRI scan whose samples were at 0.685 of the plain price.
        (Tier::Balanced, 1..=5) | (Tier::High, 1..=3) => Some(13),
        _ => None,
    }
}

/// Codes transformed bytes with the tier codec under the worker's memory plan.
///
/// When `biject_v2` selected a non-BCJ record/image/signal transform, also codes the plain
/// (`REPR_NONE`) bytes and keeps whichever produces the smaller total segment wire record
/// (breaking ties in favor of plain so decoding skips the inverse transform).
#[allow(clippy::too_many_arguments)]
fn code_segment(
    transformed: Vec<u8>,
    mut desc: StreamDescriptor,
    flags: u8,
    origin: SegmentOrigin,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    gate: Option<&HighGate>,
    mut scratch: Option<&mut StreamScratch>,
    deferred_bypass: bool,
) -> Result<EncodedSegment> {
    if !is_biject_record_or_image(&transformed, &desc) {
        return code_segment_once(
            transformed,
            desc,
            flags,
            origin,
            options,
            worker_budget,
            spare,
            dict,
            gate,
            scratch,
            deferred_bypass,
        );
    }
    debug_assert_eq!(flags, 0);

    let transformed_len = u32::try_from(transformed.len())
        .map_err(|_| Error::InvalidInput("transformed segment exceeds u32::MAX".into()))?;
    if is_cm_tier(options.tier) && can_derive_doc_events(&transformed, &desc) {
        desc.events = Vec::new();
        desc.derived_doc_events = true;
    }
    let biject_reencode = if options.tier == Tier::Turbo && options.level <= 3 {
        transformed
            .get(2..)
            .and_then(biject_v2::Spec::deserialize)
            .and_then(|(spec, used)| transformed.get(..2 + used).map(|hdr| (hdr.to_vec(), spec)))
    } else {
        None
    };

    let biject_plan = MemoryPlan::compute(worker_budget, transformed.len(), desc.kind, options.tier);
    let mut biject_payload = encode_candidate_payload(
        &transformed,
        &desc,
        &biject_plan,
        options,
        spare,
        gate,
        scratch.as_deref_mut(),
    )?;

    // Reconstruct plain bytes after the first codec pass finishes (tables are already freed),
    // then immediately release `transformed` before coding plain so peak RAM stays bounded.
    let mut plain = Vec::new();
    let decoded_ok = biject_v2::decode_bounded(&transformed, &mut plain, origin.orig_len as usize)
        && plain.len() == origin.orig_len as usize
        && crc32(&plain) == origin.orig_crc32;
    // The codec pass over `plain` only has to run where it could come out smaller.
    let keep_prediction = decoded_ok
        && clear_prediction(options.tier, options.level)
            .is_some_and(|share| uz_transforms::repr::clear_prediction_gain(&plain, &transformed, share));
    if decoded_ok {
        drop(transformed);
    } else if let Some(s) = scratch.as_deref_mut() {
        s.recycle(transformed);
    } else {
        drop(transformed);
    }
    if scratch.is_none() {
        let room = biject_plan.budget.max_bytes.saturating_sub(plain.len());
        let (reserved, used) = (biject_payload.capacity(), biject_payload.len());
        if reserved - used > reserved / 64 && reserved.saturating_add(used) <= room {
            biject_payload.shrink_to_fit();
        }
    }
    let biject_stored_len = u32::try_from(biject_payload.len())
        .map_err(|_| Error::InvalidInput("compressed segment exceeds u32::MAX".into()))?;
    let kind = desc.kind;
    let biject_seg = EncodedSegment {
        header: SegmentHeader {
            orig_len: origin.orig_len,
            transformed_len,
            stored_len: biject_stored_len,
            orig_crc32: origin.orig_crc32,
            tier: options.tier,
            level: options.level as i8,
            flags,
            desc,
        },
        payload: biject_payload,
    };
    if !decoded_ok || keep_prediction {
        return Ok(biject_seg);
    }

    // At Turbo L2/L3, `worker_budget` only leaves ~256 KiB..1.15 MiB above the smallest coded
    // level (L1), so subtracting `biject_seg.payload.len()` forces `plain` to raw store on
    // full-size segments and lets a harmful `biject_v2` transform win. Code `plain` under full
    // `worker_budget` instead: hold `biject_seg.payload` in spare memory when available, or
    // spill it first and re-encode only if `biject` wins so peak memory still honors `--mem`.
    if options.tier == Tier::Turbo && options.level <= 3 {
        let keep_slot = spare.try_take_mem(biject_seg.payload.capacity());
        if keep_slot.is_some() || biject_reencode.is_none() {
            let plain_desc = plain_descriptor(&plain, kind, false);
            let plain_seg = match code_segment_once(
                plain,
                plain_desc,
                0,
                origin,
                options,
                worker_budget,
                spare,
                None,
                gate,
                scratch,
                deferred_bypass,
            ) {
                Ok(seg) => seg,
                Err(_) => return Ok(biject_seg),
            };
            return if segment_wire_len(&plain_seg)? <= segment_wire_len(&biject_seg)? {
                Ok(plain_seg)
            } else {
                Ok(biject_seg)
            };
        }
        if let Some((biject_hdr, biject_spec)) = biject_reencode {
            return code_turbo_fast_biject_spilled(
                plain,
                kind,
                biject_seg,
                &biject_plan,
                biject_hdr,
                biject_spec,
                origin,
                options,
                worker_budget,
                spare,
                gate,
                scratch,
                deferred_bypass,
            );
        }
    }

    let plain_budget = if options.tier == Tier::Turbo {
        worker_budget.saturating_sub(biject_seg.payload.len())
    } else {
        worker_budget
    };
    let plain_desc = plain_descriptor(&plain, kind, is_cm_tier(options.tier));
    let plain_seg = match code_segment_once(
        plain,
        plain_desc,
        0,
        origin,
        options,
        plain_budget,
        spare,
        None,
        gate,
        scratch,
        deferred_bypass,
    ) {
        Ok(seg) => seg,
        Err(_) => return Ok(biject_seg),
    };

    if segment_wire_len(&plain_seg)? <= segment_wire_len(&biject_seg)? {
        Ok(plain_seg)
    } else {
        Ok(biject_seg)
    }
}

/// Compares `plain` against a Turbo L2/L3 `biject_v2` candidate without holding both payloads
/// live when `--mem` leaves no spare memory beside `worker_budget`.
///
/// Drops `biject_seg.payload` (or returns it to `scratch.payload` for reuse) before coding
/// `plain` under full `worker_budget`, and only re-runs the saved `biject_v2::Spec` and codec
/// pass if `biject` wins. Output bytes match keeping `biject_seg.payload` in memory so `1T == NT`
/// stays bit-identical.
#[allow(clippy::too_many_arguments)]
fn code_turbo_fast_biject_spilled(
    plain: Vec<u8>,
    kind: StreamKind,
    biject_seg: EncodedSegment,
    biject_plan: &MemoryPlan,
    biject_hdr: Vec<u8>,
    biject_spec: biject_v2::Spec,
    origin: SegmentOrigin,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    gate: Option<&HighGate>,
    mut scratch: Option<&mut StreamScratch>,
    deferred_bypass: bool,
) -> Result<EncodedSegment> {
    let biject_wire_len = segment_wire_len(&biject_seg)?;
    let EncodedSegment {
        header: biject_header,
        payload: biject_payload,
    } = biject_seg;
    #[cfg(feature = "cl")]
    if let Some(s) = scratch.as_deref_mut() {
        s.payload = biject_payload;
    } else {
        drop(biject_payload);
    }
    #[cfg(not(feature = "cl"))]
    drop(biject_payload);

    let plain_desc = plain_descriptor(&plain, kind, false);
    let plain_plan = MemoryPlan::compute(worker_budget, plain.len(), plain_desc.kind, options.tier);
    let orig_len = origin.orig_len as usize;
    let bypass_eligible = options.bypass_high_entropy
        && (deferred_bypass || orig_len >= MIN_BYPASS_FALLBACK_BYTES);

    if let Ok(mut plain_payload) = encode_candidate_payload(
        &plain,
        &plain_desc,
        &plain_plan,
        options,
        spare,
        gate,
        scratch.as_deref_mut(),
    ) {
        let use_bypass = bypass_eligible
            && coded_no_smaller_than_bypass(&plain_desc, plain_payload.len(), orig_len)?;
        if use_bypass {
            let bypass_wire_len = (1 + SEGMENT_HEADER_LEN)
                .saturating_add(GENERIC_DESC_LEN)
                .saturating_add(orig_len);
            if bypass_wire_len <= biject_wire_len {
                #[cfg(feature = "cl")]
                if let Some(s) = scratch {
                    s.payload = plain_payload;
                }
                let bypass_kind = if deferred_bypass {
                    StreamKind::HighEntropyRaw
                } else {
                    plain_desc.kind
                };
                return Ok(bypass_raw_segment(plain, bypass_kind, origin, options));
            }
        } else {
            let plain_wire_len = (1 + SEGMENT_HEADER_LEN)
                .saturating_add(encode_stream_descriptor(&plain_desc)?.len())
                .saturating_add(plain_payload.len());
            if plain_wire_len <= biject_wire_len {
                match scratch {
                    Some(s) => s.recycle(plain),
                    None => {
                        drop(plain);
                        #[cfg(feature = "cl")]
                        uz_models::trim_payload(&mut plain_payload, plain_plan.budget.max_bytes);
                    }
                }
                let stored_len = u32::try_from(plain_payload.len()).map_err(|_| {
                    Error::InvalidInput("compressed segment exceeds u32::MAX".into())
                })?;
                let header = SegmentHeader {
                    orig_len: origin.orig_len,
                    transformed_len: origin.orig_len,
                    stored_len,
                    orig_crc32: origin.orig_crc32,
                    tier: options.tier,
                    level: options.level as i8,
                    flags: 0,
                    desc: plain_desc,
                };
                return Ok(EncodedSegment {
                    header,
                    payload: plain_payload,
                });
            }
        }
        #[cfg(feature = "cl")]
        if let Some(s) = scratch.as_deref_mut() {
            s.payload = plain_payload;
        } else {
            drop(plain_payload);
        }
        #[cfg(not(feature = "cl"))]
        drop(plain_payload);
    }

    let mut re_transformed = Vec::with_capacity(biject_hdr.len().saturating_add(plain.len()));
    biject_v2::forward(&plain, &mut re_transformed, &biject_spec);
    drop(plain);
    re_transformed.splice(0..0, biject_hdr);
    debug_assert_eq!(re_transformed.len(), biject_header.transformed_len as usize);

    let mut re_payload = encode_candidate_payload(
        &re_transformed,
        &biject_header.desc,
        biject_plan,
        options,
        spare,
        gate,
        scratch.as_deref_mut(),
    )?;
    debug_assert_eq!(re_payload.len(), biject_header.stored_len as usize);
    match scratch {
        Some(s) => s.recycle(re_transformed),
        None => {
            drop(re_transformed);
            #[cfg(feature = "cl")]
            uz_models::trim_payload(&mut re_payload, biject_plan.budget.max_bytes);
        }
    }
    Ok(EncodedSegment {
        header: biject_header,
        payload: re_payload,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_one_segment(
    raw: Vec<u8>,
    scan: ScanResult,
    deferred_bypass: bool,
    options: &ArchiveOptions,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    gate: Option<&HighGate>,
    scratch: Option<&mut StreamScratch>,
) -> Result<EncodedSegment> {
    let origin = SegmentOrigin::of(&raw)?;
    #[cfg(test)]
    crate::pipeline_tests::hit(origin.orig_crc32);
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
    code_segment(
        transformed,
        desc,
        flags,
        origin,
        options,
        worker_budget,
        spare,
        dict,
        gate,
        scratch,
        deferred_bypass,
    )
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
/// half the memory ceiling (`-s 16 -m 256`, `-s 24 -m 900`). Turbo L1 to L5 never run
/// `pred_wrt`, so they start coding at the first segment.
fn shared_dict_lookahead(options: &ArchiveOptions, seg_window: usize) -> usize {
    if !matches!(options.tier, Tier::Turbo | Tier::Balanced)
        || (options.tier == Tier::Turbo && options.level <= 5)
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
fn par_map<T, R, F>(items: Vec<T>, slots: usize, affinity: CorePreference, f: F) -> Result<Vec<R>>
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
            scope.spawn(|| {
                let _cores = affinity.worker();
                loop {
                    let Some((i, item)) = lock_unpoison(&queue).pop_front() else {
                        break;
                    };
                    let r = f(item);
                    lock_unpoison(&results)[i] = Some(r);
                }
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
    Done(Vec<u8>, StreamDescriptor, SegmentOrigin, bool),
    /// Transform stopped at its `pred_wrt` layer.
    Pw(PwPending, SegmentOrigin, bool),
}

fn prepare_segment(
    raw: Vec<u8>,
    scan: ScanResult,
    deferred_bypass: bool,
    options: &ArchiveOptions,
) -> Result<Prepared> {
    let origin = SegmentOrigin::of(&raw)?;
    if options.bypass_high_entropy && scan.is_high_entropy {
        return Ok(Prepared::Coded(bypass_segment(raw, &scan, origin, options)));
    }
    Ok(match apply_owned_staged(raw, options.tier, scan.kind, 1, options.level) {
        Staged::Done(t, d) => Prepared::Done(t, d, origin, deferred_bypass),
        Staged::Pw(pending) => Prepared::Pw(pending, origin, deferred_bypass),
    })
}

/// Prepared work item for one segment entering the single coding pass.
enum SegmentWork {
    Raw(CutSegment),
    Prepared {
        data: Vec<u8>,
        desc: StreamDescriptor,
        flags: u8,
        origin: SegmentOrigin,
        deferred_bypass: bool,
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
    scratch: Option<&mut StreamScratch>,
) -> Result<EncodedSegment> {
    let _busy = spare.enter();
    match work {
        SegmentWork::Raw(segment) => {
            let (raw, scan, deferred_bypass) = segment.classify_for_encode(options.tier);
            encode_one_segment(
                raw,
                scan,
                deferred_bypass,
                options,
                worker_budget,
                spare,
                dict,
                gate,
                scratch,
            )
        }
        SegmentWork::Prepared {
            data,
            desc,
            flags,
            origin,
            deferred_bypass,
        } => code_segment(
            data,
            desc,
            flags,
            origin,
            options,
            worker_budget,
            spare,
            dict,
            gate,
            scratch,
            deferred_bypass,
        ),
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
        Prepared::Done(data, desc, origin, deferred_bypass) => SegmentWork::Prepared {
            data,
            desc,
            flags: 0,
            origin,
            deferred_bypass,
        },
        Prepared::Pw(pending, origin, deferred_bypass) => {
            let (data, desc) = pending.finish_local();
            SegmentWork::Prepared {
                data,
                desc,
                flags: 0,
                origin,
                deferred_bypass,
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
    raws: Vec<CutSegment>,
    options: &ArchiveOptions,
    worker_budget: usize,
    slots: usize,
    affinity: CorePreference,
) -> Result<LookaheadPrepared> {
    let preps = par_map(raws, slots, affinity, |segment| {
        let (raw, scan, deferred_bypass) = segment.classify_for_encode(options.tier);
        prepare_segment(raw, scan, deferred_bypass, options)
    })?;
    let qualifying: Vec<&PwPending> = preps
        .iter()
        .filter_map(|p| match p {
            Prepared::Pw(pending, _, _) if pending.selects_pw() => Some(pending),
            _ => None,
        })
        .collect();
    let dict = match qualifying.first() {
        Some(first) if qualifying.len() >= 2 => {
            let cfg = first.config().clone();
            let same: Vec<&PwPending> = qualifying.into_iter().filter(|p| *p.config() == cfg).collect();
            if same.len() >= 2 {
                PwPending::build_shared_dict(&same, &cfg)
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
    let evaluated = par_map(preps, slots, affinity, |prep| {
        Ok(match prep {
            Prepared::Pw(pending, origin, deferred_bypass) => {
                let cand = pending.shared_candidate(d_ref).map(|(sdata, sdesc)| {
                    let base_len = pending.local_len().unwrap_or_else(|| pending.pre().len());
                    let saving = base_len.saturating_sub(sdata.len());
                    (sdata, sdesc, saving)
                });
                (Prepared::Pw(pending, origin, deferred_bypass), cand)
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
                    let (origin, deferred_bypass) = match prep {
                        Prepared::Pw(_, origin, deferred_bypass) => (origin, deferred_bypass),
                        Prepared::Done(_, _, origin, deferred_bypass) => (origin, deferred_bypass),
                        Prepared::Coded(seg) => return SegmentWork::Bypass(seg),
                    };
                    SegmentWork::Prepared {
                        data,
                        desc,
                        flags: SEG_FLAG_SHARED_WRT_DICT,
                        origin,
                        deferred_bypass,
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
    queued: &mut VecDeque<CutSegment>,
    count: usize,
    reader: &mut R,
    pending: &mut Pending,
    eof: &mut bool,
    seg_window: usize,
    bufs: &mut Vec<Vec<u8>>,
) -> Result<()> {
    while queued.len() < count {
        match read_next_segment(reader, pending, eof, seg_window, bufs)? {
            Some(seg) => queued.push_back(seg),
            None => break,
        }
    }
    Ok(())
}

/// Pops the next prepared/buffered lookahead item, or reads the next raw segment from `reader`.
fn next_work<R: Read>(
    ahead_work: &mut VecDeque<SegmentWork>,
    queued: &mut VecDeque<CutSegment>,
    reader: &mut R,
    pending: &mut Pending,
    eof: &mut bool,
    seg_window: usize,
    bufs: &mut Vec<Vec<u8>>,
) -> Result<Option<SegmentWork>> {
    if let Some(w) = ahead_work.pop_front() {
        return Ok(Some(w));
    }
    if let Some(segment) = queued.pop_front() {
        return Ok(Some(SegmentWork::Raw(segment)));
    }
    Ok(read_next_segment(reader, pending, eof, seg_window, bufs)?.map(SegmentWork::Raw))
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

    fn emit_segment<W: Write>(&mut self, writer: &mut W, seg: &EncodedSegment) -> Result<()> {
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
    let spare = SpareThreads::new(clamp_workers(options.threads));
    compress_with(reader, writer, options, &spare, CorePreference::for_threads(options.threads), None)
}

/// [`compress_stream`] with the buffers and tables that earlier streams left in `scratch`, and the same
/// archive. Only a stream coded by one worker (`threads: 1`) leaves anything there.
///
/// # Errors
///
/// As [`compress_stream`]. `scratch` stays fit for use.
pub fn compress_stream_reusing<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    options: &ArchiveOptions,
    scratch: &mut StreamScratch,
) -> Result<ArchiveInfo> {
    let spare = SpareThreads::new(clamp_workers(options.threads));
    compress_with(
        reader,
        writer,
        options,
        &spare,
        CorePreference::for_threads(options.threads),
        Some(scratch),
    )
}

/// Effective segment window used by [`compress_with`] for `options`.
pub(crate) fn effective_segment_window(options: &ArchiveOptions) -> usize {
    segment_window_plan(options).seg_window
}

/// [`compress_stream`] with its threads counted in `spare`, and what `scratch` holds.
pub(crate) fn compress_with<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    options: &ArchiveOptions,
    spare: &SpareThreads,
    affinity: CorePreference,
    mut scratch: Option<&mut StreamScratch>,
) -> Result<ArchiveInfo> {
    options.validate()?;
    let options = &options.resolved();
    ensure_tier_enabled(options.tier)?;

    let window_plan = segment_window_plan(options);
    let (mut active_workers, worker_budget, _) = encode_schedule(options);
    let _cores = affinity.worker();
    let seg_window = window_plan.seg_window;
    // Parallel High/Balanced workers code side by side only segments their bound covers.
    #[cfg(any(feature = "cc", feature = "cb"))]
    let high_gate = (matches!(options.tier, Tier::High | Tier::Balanced) && active_workers > 1)
        .then(|| HighGate {
            lock: std::sync::RwLock::new(()),
            max_transformed: high_transformed_cap(seg_window),
        });
    #[cfg(not(any(feature = "cc", feature = "cb")))]
    let high_gate: Option<HighGate> = None;

    // Stays empty without a scratch.
    let mut bufs = scratch.as_deref_mut().map(|s| std::mem::take(&mut s.bufs)).unwrap_or_default();
    let mut pending = Pending {
        bytes: take_largest(&mut bufs),
        cut_rule: CutRule::for_options(options),
        header: Some(0),
        ..Pending::default()
    };
    let mut input_eof = false;
    let mut queued: VecDeque<CutSegment> = VecDeque::new();

    // Turbo levels 6..=9 code a segment on two threads when the workers leave the memory for it.
    // Where memory sets the number of workers, segments are read ahead to learn if there are
    // fewer. One less than the workers is enough: if input is left, it holds the last one.
    // A worker only makes way for helpers when there is input left after one segment more than
    // the workers: up to there, all of them side by side are as fast or faster.
    let lends = options.tier == Tier::Turbo && options.level >= 6;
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
        read_ahead(&mut queued, ahead, reader, &mut pending, &mut input_eof, seg_window, &mut bufs)?;
        if queued.len() >= 2 {
            let raws: Vec<_> = queued.drain(..).collect();
            let more = count_to.saturating_sub(raws.len());
            let prepare = move || {
                let _cores = affinity.worker();
                shared_dict_lookahead_prepare(raws, options, worker_budget, active_workers, affinity)
            };
            lookahead = if more == 0 {
                prepare()?
            } else {
                // The transforms leave this thread idle. What it reads meanwhile, one window a
                // segment, takes the place of workers that have not started.
                std::thread::scope(|scope| {
                    let prepared = scope.spawn(prepare);
                    let read =
                        read_ahead(&mut queued, more, reader, &mut pending, &mut input_eof, seg_window, &mut bufs);
                    let prepared = prepared.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    read.and(prepared)
                })?
            };
        }
    } else if count_to > 0 {
        read_ahead(&mut queued, count_to, reader, &mut pending, &mut input_eof, seg_window, &mut bufs)?;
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
            cb_encode_workers_for_window(options, seg_window, avail)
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

    struct SlackReset<'a>(&'a SpareThreads);
    impl Drop for SlackReset<'_> {
        fn drop(&mut self) {
            self.0.set_mem_slack(0);
        }
    }
    // What the workers leave to the helpers, and how many more segments may wait behind a slow one.
    let (helper_mem, extra) = match options.tier {
        Tier::Turbo => {
            // What a helper takes, also where the segments are too short to count on one.
            // Turbo L2/L3 workers may hold a `biject_v2` payload while coding `plain` under full
            // `worker_budget`; leave slack for it before spending leftover ceiling on reorder slots.
            let turbo_fast_biject = matches!(options.level, 2 | 3);
            let helper = if lends {
                turbo_helper_bytes(options.level, usize::MAX).unwrap_or(0)
            } else if turbo_fast_biject {
                seg_window / 2
            } else {
                0
            };
            let waiting = buffered.saturating_sub(slots).max(1) + 1;
            let (mem, extra) = HelperMemory::with_reorder_room(
                max_mem,
                active_workers,
                slots,
                worker_budget,
                seg_window,
                waiting,
                helper,
            );
            let helper_mem = if lends {
                mem
            } else if turbo_fast_biject {
                HelperMemory { slack: mem.slack, per_worker: 0 }
            } else {
                HelperMemory::default()
            };
            (helper_mem, extra)
        }
        #[cfg(feature = "cb")]
        Tier::Balanced => {
            let sched = cb_encode_schedule(active_workers, max_mem, options.level, seg_window);
            let free = sched.footprint.free(active_workers, max_mem);
            (HelperMemory::default(), reorder_room(free, active_workers, seg_window))
        }
        #[cfg(feature = "cc")]
        Tier::High => {
            let sched = high_encode_schedule(active_workers, max_mem, worker_budget, options.level, seg_window);
            let free = sched.footprint.free(active_workers, max_mem);
            // The bound counts a segment outside for each worker: the helpers may take all the rest.
            let slack = if options.level >= 3 { free } else { 0 };
            (HelperMemory { slack, per_worker: 0 }, reorder_room(free, active_workers, seg_window))
        }
        // The budgets of the CM tiers do not tell what they leave.
        _ => (HelperMemory::default(), 0),
    };
    let max_in_flight = if active_workers <= 1 {
        1
    } else {
        active_workers.saturating_add(1).saturating_add(extra)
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
            &mut bufs,
        )? {
            let encoded =
                run_segment_work(work, options, worker_budget, spare, dict, None, scratch.as_deref_mut())?;
            tracker.emit_segment(writer, &encoded)?;
            if let Some(scratch) = scratch.as_deref_mut() {
                scratch.keep_payload(encoded);
                bufs.append(&mut scratch.bufs);
                bufs.truncate(SCRATCH_BUFS);
            }
        }
        if let Some(scratch) = scratch {
            bufs.push(pending.bytes);
            bufs.truncate(SCRATCH_BUFS);
            scratch.bufs = bufs;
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
        let fail_pipe = |e: Error| {
            let mut st = lock_unpoison(&pipe);
            if st.err.is_none() {
                st.err = Some(e);
            }
            st.eof = true;
            cv_work.notify_all();
            cv_main.notify_all();
        };
        let end_on_panic = || EndOnPanic(|| fail_pipe(Error::InvalidInput("an encoder thread panicked".into())));

        std::thread::scope(|scope| {
            let _end = end_on_panic();
            for _ in 0..active_workers {
                scope.spawn(|| {
                    let _end = end_on_panic();
                    let _cores = affinity.worker();
                    loop {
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
                        match run_segment_work(job.work, options, worker_budget, spare, dict, high_gate.as_ref(), None) {
                            Ok(encoded) => {
                                let mut st = lock_unpoison(&pipe);
                                if st.err.is_some() {
                                    return;
                                }
                                st.ready.insert(job.seq, encoded);
                                cv_main.notify_one();
                            }
                            Err(e) => {
                                fail_pipe(e);
                                return;
                            }
                        }
                    }
                });
            }

            let _coordinator = affinity.coordinator();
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
                    if let Err(e) = tracker.emit_segment(writer, &seg) {
                        fail_pipe(e);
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
                        &mut bufs,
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
                            fail_pipe(e);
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
    let mut scratch = DecodeScratch::new();
    let (decoded, _, _) =
        decode_one_segment_reusing(header, payload, worker_budget, spare, dict, &mut scratch, None, None)?;
    Ok(decoded)
}

pub(crate) type DecodedReused = (Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>);

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_one_segment_reusing(
    header: SegmentHeader,
    payload: Vec<u8>,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    scratch: &mut DecodeScratch,
    transformed_reuse: Option<Vec<u8>>,
    out_reuse: Option<Vec<u8>>,
) -> Result<DecodedReused> {
    #[cfg(test)]
    crate::pipeline_tests::hit(header.orig_crc32);
    let _busy = spare.enter();
    let dict = if (header.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
        Some(dict.ok_or_else(|| {
            Error::CorruptStream("segment uses a shared dictionary the archive does not have".into())
        })?)
    } else {
        None
    };
    let (decoded, recycled_payload, recycled_spare) = if (header.flags & SEG_FLAG_BYPASS_STORE) != 0 {
        (payload, transformed_reuse, out_reuse)
    } else {
        ensure_tier_enabled(header.tier)?;
        let plan = MemoryPlan::compute(
            worker_budget,
            header.transformed_len as usize,
            header.desc.kind,
            header.tier,
        );
        #[cfg(feature = "cl")]
        let (transformed, rec_payload) = if header.tier == Tier::Turbo {
            let mut t = transformed_reuse.unwrap_or_default();
            uz_models::decode_cl_into(&payload, &plan, &mut t, scratch.cl())?;
            (t, Some(payload))
        } else {
            let _ = (scratch, transformed_reuse);
            let t = decode_tier_payload(
                &payload,
                &header.desc,
                &plan,
                i32::from(header.level),
                spare,
            )?;
            (t, Some(payload))
        };
        #[cfg(not(feature = "cl"))]
        let (transformed, rec_payload) = {
            let _ = (scratch, transformed_reuse);
            let t = decode_tier_payload(
                &payload,
                &header.desc,
                &plan,
                i32::from(header.level),
                spare,
            )?;
            (t, Some(payload))
        };
        if transformed.len() != header.transformed_len as usize {
            return Err(Error::CorruptStream(
                "decoded transformed segment length mismatch".into(),
            ));
        }
        let (dec, spare_buf) =
            uz_transforms::undo_owned_shared_into_bounded(
                transformed,
                &header.desc,
                dict,
                out_reuse.unwrap_or_default(),
                header.orig_len as usize,
            )?;
        (dec, rec_payload, Some(spare_buf))
    };

    if decoded.len() != header.orig_len as usize {
        return Err(Error::CorruptStream(
            "decoded segment length does not match header orig_len".into(),
        ));
    }
    if crc32(&decoded) != header.orig_crc32 {
        return Err(Error::CorruptStream("segment CRC-32 mismatch".into()));
    }
    Ok((decoded, recycled_payload, recycled_spare))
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
    read_next_record_reusing(reader, archive_pos, max_mem_bytes, has_dict, None)
}

/// Reads the header of a segment record behind its tag, and refuses one that the decoder must not
/// allocate for. Also returns the length of the header.
fn read_checked_segment_header<R: Read>(
    reader: &mut R,
    max_mem_bytes: usize,
    has_dict: bool,
) -> Result<(SegmentHeader, u64)> {
    let (header, hdr_bytes) = read_segment_header(reader, max_mem_bytes)?;
    if header.orig_len == 0 {
        return Err(Error::CorruptStream("zero-length segment in UZv2 archive".into()));
    }
    if (header.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 && !has_dict {
        return Err(Error::CorruptStream(
            "segment uses a shared dictionary the archive does not have".into(),
        ));
    }
    let orig_len = header.orig_len as usize;
    if orig_len > MAX_SEGMENT_BYTES
        || header.transformed_len as usize > MAX_SEGMENT_BYTES.saturating_add(1 << 20)
    {
        return Err(Error::CorruptStream(
            "segment uncompressed length exceeds format limit".into(),
        ));
    }
    if orig_len > max_mem_bytes || header.stored_len as usize > max_mem_bytes {
        return Err(Error::InvalidInput(
            "segment size exceeds decoder memory ceiling".into(),
        ));
    }
    Ok((header, hdr_bytes))
}

fn read_next_record_reusing<R: Read>(
    reader: &mut R,
    archive_pos: u64,
    max_mem_bytes: usize,
    has_dict: bool,
    payload_reuse: Option<Vec<u8>>,
) -> Result<NextRecord> {
    let mut tag = [0u8; 1];
    read_exact_checked(reader, &mut tag, "archive record tag")?;
    match tag[0] {
        RECORD_SEGMENT => {
            let (header, hdr_bytes) = read_checked_segment_header(reader, max_mem_bytes, has_dict)?;
            let mut payload = try_reuse_vec(payload_reuse, header.stored_len as usize, "segment payload")?;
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
    check_decode_ceiling(max_mem_bytes)?;

    let affinity = CorePreference::for_threads(threads);
    let _cores = affinity.worker();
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
                || has_many_events(&header, archive_header.default_seg_bytes as usize)
                || !cfg!(feature = "multi-thread")
            {
                // A first segment too large for a slot: everything decodes in turn.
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

            let seg_default = archive_header.default_seg_bytes as usize;
            let recycle_cap = seg_default.saturating_add(seg_default / 64 + (128 << 10));
            let is_turbo_dec = header.tier == Tier::Turbo;
            let (pool_cap, out_pool_cap) = if is_turbo_dec {
                decode_pool_caps(active_workers, pool_mem, recycle_cap)
            } else {
                (0, 0)
            };
            // How many more segments may wait behind a slow one. The buffers of the pools come first.
            let extra = match (&high, &cb) {
                #[cfg(feature = "cc")]
                (Some(h), _) => reorder_room(h.footprint.free(h.workers, pool_mem), h.workers, seg_default),
                #[cfg(feature = "cb")]
                (_, Some(c)) => reorder_room(c.footprint.free(c.workers, pool_mem), c.workers, seg_default),
                _ if is_turbo_dec => {
                    let waiting = 2 + pool_cap + out_pool_cap;
                    let slots = active_workers;
                    HelperMemory::with_reorder_room(pool_mem, slots, slots, first_needed, recycle_cap, waiting, 0)
                        .1
                        .min(TURBO_DECODE_ROOM)
                }
                _ => 0,
            };

            if active_workers <= 1 {
                let mut dec_scratch = DecodeScratch::new();
                let mut payload_pool = BufPool::new(pool_cap, recycle_cap);
                let mut out_pool = BufPool::new(out_pool_cap, recycle_cap);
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
                let (decoded, rec_p, rec_s) = decode_one_segment_reusing(
                    header,
                    payload,
                    first_budget,
                    spare,
                    dict,
                    &mut dec_scratch,
                    out_pool.pop(),
                    out_pool.pop(),
                )?;
                if let Some(p) = rec_p {
                    payload_pool.push(p);
                }
                if let Some(s) = rec_s {
                    out_pool.push(s);
                }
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
                out_pool.push(decoded);
                archive_pos = archive_pos
                    .checked_add(record_bytes)
                    .ok_or_else(|| Error::CorruptStream("archive offset overflow".into()))?;

                loop {
                    match read_next_record_reusing(
                        reader,
                        archive_pos,
                        pool_mem,
                        dict.is_some(),
                        payload_pool.pop(),
                    )? {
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
                            let (decoded, rec_p, rec_s) = decode_one_segment_reusing(
                                header,
                                payload,
                                budget,
                                spare,
                                dict,
                                &mut dec_scratch,
                                out_pool.pop(),
                                out_pool.pop(),
                            )?;
                            if let Some(p) = rec_p {
                                payload_pool.push(p);
                            }
                            if let Some(s) = rec_s {
                                out_pool.push(s);
                            }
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
                            out_pool.push(decoded);
                            archive_pos = archive_pos
                                .checked_add(record_bytes)
                                .ok_or_else(|| {
                                    Error::CorruptStream("archive offset overflow".into())
                                })?;
                        }
                    }
                }
            } else {
                let worker_budget = pool_mem.saturating_sub(extra * recycle_cap) / active_workers;
                let max_in_flight = active_workers.saturating_add(1).saturating_add(extra);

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
                    free_payload: BufPool,
                    free_out: BufPool,
                    eof: bool,
                    err: Option<Error>,
                }

                let pipe = Mutex::new(DecodePipe {
                    in_queue: VecDeque::with_capacity(max_in_flight),
                    ready: BTreeMap::new(),
                    free_payload: BufPool::new(pool_cap, recycle_cap),
                    free_out: BufPool::new(out_pool_cap, recycle_cap),
                    eof: false,
                    err: None,
                });
                let cv_work = Condvar::new();
                let cv_main = Condvar::new();
                let mut found_trailer: Option<EndTrailer> = None;
                let fail_pipe = |e: Error| {
                    let mut st = lock_unpoison(&pipe);
                    if st.err.is_none() {
                        st.err = Some(e);
                    }
                    st.eof = true;
                    cv_work.notify_all();
                    cv_main.notify_all();
                };
                let end_on_panic =
                    || EndOnPanic(|| fail_pipe(Error::CorruptStream("a decoder thread panicked".into())));

                std::thread::scope(|scope| {
                    let _end = end_on_panic();
                    for _ in 0..active_workers {
                        scope.spawn(|| {
                            let _end = end_on_panic();
                            let _cores = affinity.worker();
                            let mut dec_scratch = DecodeScratch::new();
                            loop {
                                let (job, t_reuse, o_reuse) = {
                                    let mut st = lock_unpoison(&pipe);
                                    loop {
                                        if st.err.is_some() {
                                            return;
                                        }
                                        if let Some(j) = st.in_queue.pop_front() {
                                            let tr = st.free_out.pop();
                                            let or = st.free_out.pop();
                                            break (j, tr, or);
                                        }
                                        if st.eof {
                                            return;
                                        }
                                        st = wait_unpoison(&cv_work, st);
                                    }
                                };
                                match decode_one_segment_reusing(
                                    job.header,
                                    job.payload,
                                    job.budget,
                                    spare,
                                    dict,
                                    &mut dec_scratch,
                                    t_reuse,
                                    o_reuse,
                                ) {
                                    Ok((raw, rec_p, rec_s)) => {
                                        let mut st = lock_unpoison(&pipe);
                                        if st.err.is_some() {
                                            return;
                                        }
                                        if let Some(p) = rec_p {
                                            st.free_payload.push(p);
                                        }
                                        if let Some(s) = rec_s {
                                            st.free_out.push(s);
                                        }
                                        st.ready.insert(job.seq, ReadyDecoded { raw });
                                        cv_main.notify_one();
                                    }
                                    Err(e) => {
                                        fail_pipe(e);
                                        return;
                                    }
                                }
                            }
                        });
                    }

                    let _coordinator = affinity.coordinator();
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
                            fail_pipe(Error::CorruptStream("archive offset overflow".into()));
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
                                fail_pipe(Error::CorruptStream("internal decoder sequence mismatch".into()));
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
                                fail_pipe(e);
                                return;
                            }
                            if is_turbo_dec {
                                lock_unpoison(&pipe).free_out.push(done.raw);
                            }
                            next_write += 1;
                        }
                        if aborted {
                            break;
                        }

                        let in_flight = next_submit - next_write;
                        if !reader_done && in_flight < max_in_flight {
                            let p_reuse = lock_unpoison(&pipe).free_payload.pop();
                            match read_next_record_reusing(
                                reader,
                                archive_pos,
                                pool_mem,
                                dict.is_some(),
                                p_reuse,
                            ) {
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
                                            fail_pipe(e);
                                            return;
                                        }
                                    };
                                    archive_pos = match archive_pos.checked_add(record_bytes) {
                                        Some(p) => p,
                                        None => {
                                            fail_pipe(Error::CorruptStream("archive offset overflow".into()));
                                            return;
                                        }
                                    };

                                    let heavy = match (&high, &cb) {
                                        (Some(h), _) => !h.fits(&header, &payload),
                                        (_, Some(c)) => !c.fits(&header, &payload),
                                        // Nor may a segment wait that is longer than those counted.
                                        (None, None) => {
                                            let longest = payload.len().max(header.orig_len as usize);
                                            needed > worker_budget
                                                || extra > 0 && longest > recycle_cap
                                                || has_many_events(&header, seg_default)
                                        }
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
                                                    fail_pipe(Error::CorruptStream(
                                                        "internal decoder sequence mismatch".into(),
                                                    ));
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
                                                    fail_pipe(e);
                                                    return;
                                                }
                                                if is_turbo_dec {
                                                    lock_unpoison(&pipe).free_out.push(done.raw);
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
                                                    fail_pipe(e);
                                                    return;
                                                }
                                            }
                                            Err(e) => {
                                                fail_pipe(e);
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
                                    fail_pipe(e);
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

    let info =
        finish_archive(reader, &archive_header, archive_pos, &end_trailer, orig_offset, global_crc32, segments)?;
    if let Some(w) = writer {
        w.flush()?;
    }
    Ok(info)
}

fn check_decode_ceiling(max_mem_bytes: usize) -> Result<()> {
    if max_mem_bytes < MIN_MAX_MEM_BYTES {
        return Err(Error::InvalidInput(format!(
            "decoder memory ceiling must be at least {MIN_MAX_MEM_BYTES} bytes (got {max_mem_bytes})"
        )));
    }
    Ok(())
}

/// Checks the end of an archive against its decoded `segments`: the trailer at `archive_pos`, then
/// what `reader` holds behind it.
fn finish_archive<R: Read>(
    reader: &mut R,
    archive_header: &ArchiveHeader,
    archive_pos: u64,
    end_trailer: &EndTrailer,
    orig_offset: u64,
    global_crc32: u32,
    segments: Vec<SegmentSummary>,
) -> Result<ArchiveInfo> {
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
    expect_archive_end(reader, total_comp_bytes, has_index)?;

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
/// Reads `reader` to its end: a `UZ2D` catalog may follow the stream, and nothing else. For an archive
/// inside a longer input, pass a reader that ends with it, such as [`Read::take`]. The catalog is only
/// checked as a whole here; [`ArchiveReader`](crate::ArchiveReader) reads its entries.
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

/// [`decompress_stream`] on the calling thread, from memory to memory, with the buffers and tables that
/// earlier streams left in `scratch`.
///
/// The payloads are read where they are, and a Turbo segment without a stream transform is decoded
/// straight into `out`. `out` may be longer than the content, whose length is
/// [`ArchiveInfo::total_orig_bytes`].
///
/// # Errors
///
/// As [`decompress_stream`], and [`Error::InvalidInput`] when the content does not fit in `out`. `out`
/// then holds part of it, unchecked, and `scratch` stays fit for use.
pub fn decompress_slice(
    archive: &[u8],
    out: &mut [u8],
    max_mem_bytes: usize,
    scratch: &mut StreamScratch,
) -> Result<ArchiveInfo> {
    check_decode_ceiling(max_mem_bytes)?;
    let spare = SpareThreads::new(1);
    let mut input = archive;
    let archive_header = read_archive_header(&mut input)?;
    let mut archive_pos = ARCHIVE_HEADER_LEN as u64;
    let shared_dict = if (archive_header.flags & ARCHIVE_FLAG_SHARED_DICT) != 0 {
        let (d, record_len) = read_shared_dict(&mut input, max_mem_bytes)?;
        archive_pos += record_len;
        Some(d)
    } else {
        None
    };
    let dict = shared_dict.as_ref();
    let pool_mem = max_mem_bytes
        .saturating_sub(dict.map_or(0, SharedPwDict::heap_bytes))
        .max(MIN_MAX_MEM_BYTES);
    let mut segments = Vec::new();
    let mut global_crc32 = 0u32;
    let mut free = out;
    let mut orig_offset = 0u64;
    let end_trailer = loop {
        let mut tag = [0u8; 1];
        read_exact_checked(&mut input, &mut tag, "archive record tag")?;
        match tag[0] {
            RECORD_SEGMENT => {}
            RECORD_END => break read_end_trailer(&mut input)?,
            other => {
                return Err(Error::CorruptStream(format!("unexpected archive record tag 0x{other:02x}")));
            }
        }
        let (header, hdr_bytes) = read_checked_segment_header(&mut input, pool_mem, dict.is_some())?;
        let (payload, rest) = input
            .split_at_checked(header.stored_len as usize)
            .ok_or_else(|| Error::CorruptStream("truncated segment payload".into()))?;
        input = rest;
        let (dst, rest) = std::mem::take(&mut free)
            .split_at_mut_checked(header.orig_len as usize)
            .ok_or_else(|| Error::InvalidInput("content does not fit in the output buffer".into()))?;
        free = rest;
        segments.push(SegmentSummary {
            orig_offset,
            comp_offset: archive_pos,
            orig_len: header.orig_len,
            stored_len: header.stored_len,
            tier: header.tier,
            kind: header.desc.kind,
            flags: header.flags,
        });
        global_crc32 = crc32_combine(global_crc32, header.orig_crc32, u64::from(header.orig_len));
        // Neither can overflow: both count bytes of slices.
        orig_offset += u64::from(header.orig_len);
        archive_pos += 1 + hdr_bytes + u64::from(header.stored_len);
        let budget = if is_cm_tier(header.tier) {
            decode_budget_for_segment(&header, &archive_header, pool_mem)?
        } else {
            pool_mem
        };
        decode_segment_to_slice(header, payload, budget, &spare, dict, scratch, dst)?;
    };
    finish_archive(&mut input, &archive_header, archive_pos, &end_trailer, orig_offset, global_crc32, segments)
}

/// Decodes and checks one segment into `dst`, which has its length.
fn decode_segment_to_slice(
    header: SegmentHeader,
    payload: &[u8],
    budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
    scratch: &mut StreamScratch,
    dst: &mut [u8],
) -> Result<()> {
    let direct_crc = if (header.flags & SEG_FLAG_BYPASS_STORE) != 0 && payload.len() == dst.len() {
        dst.copy_from_slice(payload);
        Some(crc32(dst))
    } else {
        decode_untransformed(&header, payload, budget, scratch, dst)?
    };
    let direct_crc = match direct_crc {
        None => decode_same_length(&header, payload, budget, scratch, dst)?,
        crc => crc,
    };
    if let Some(crc) = direct_crc {
        if crc != header.orig_crc32 {
            return Err(Error::CorruptStream("segment CRC-32 mismatch".into()));
        }
        return Ok(());
    }

    let StreamScratch { dec, bufs, .. } = scratch;
    // Only Turbo writes its transformed segment into a buffer it is given.
    let transformed = (header.tier == Tier::Turbo).then(|| take_largest(bufs));
    let restored = take_largest(bufs);
    let mut coded = take_largest(bufs);
    coded.extend_from_slice(payload);
    let (decoded, coded, spare_buf) =
        decode_one_segment_reusing(header, coded, budget, spare, dict, dec, transformed, Some(restored))?;
    // The segment has the length its header gives, that of `dst`.
    dst.copy_from_slice(&decoded);
    for buf in [Some(decoded), coded, spare_buf].into_iter().flatten() {
        scratch.recycle(buf);
    }
    Ok(())
}

/// Decodes a Turbo segment that is not transformed straight into `dst` and returns the CRC-32 of `dst`.
/// `None`: it is another segment, and nothing was done.
#[cfg(feature = "cl")]
fn decode_untransformed(
    header: &SegmentHeader,
    payload: &[u8],
    budget: usize,
    scratch: &mut StreamScratch,
    dst: &mut [u8],
) -> Result<Option<u32>> {
    let direct = header.tier == Tier::Turbo
        && header.flags & (SEG_FLAG_BYPASS_STORE | SEG_FLAG_SHARED_WRT_DICT) == 0
        && header.desc.repr_id == uz_transforms::repr::REPR_NONE
        && header.transformed_len == header.orig_len;
    if !direct {
        return Ok(None);
    }
    let plan = MemoryPlan::compute(budget, dst.len(), header.desc.kind, header.tier);
    uz_models::decode_cl_to_slice(payload, &plan, dst, scratch.dec.cl()).map(Some)
}

/// Decodes a Turbo segment whose transform keeps the length, a `biject_v2` one or a branch filter,
/// and undoes it in `dst`. Returns the CRC-32 of `dst`. `None`: as for [`decode_untransformed`].
#[cfg(feature = "cl")]
fn decode_same_length(
    header: &SegmentHeader,
    payload: &[u8],
    budget: usize,
    scratch: &mut StreamScratch,
    dst: &mut [u8],
) -> Result<Option<u32>> {
    if header.tier != Tier::Turbo || header.flags & (SEG_FLAG_BYPASS_STORE | SEG_FLAG_SHARED_WRT_DICT) != 0 {
        return Ok(None);
    }
    let transformed_len = header.transformed_len as usize;
    let plan = MemoryPlan::compute(budget, transformed_len, header.desc.kind, header.tier);
    if let Some(filter) = uz_transforms::dag::branch_filter(&header.desc) {
        if transformed_len != dst.len() {
            return Err(Error::CorruptStream("decoded segment length does not match header orig_len".into()));
        }
        uz_models::decode_cl_to_slice(payload, &plan, dst, scratch.dec.cl())?;
        uz_transforms::bcj::decode_inplace(filter, dst);
    } else if header.desc.repr_id == uz_transforms::repr::REPR_BIJECT {
        let mut transformed = take_largest(&mut scratch.bufs);
        uz_models::decode_cl_into(payload, &plan, &mut transformed, scratch.dec.cl())?;
        if transformed.len() != transformed_len {
            return Err(Error::CorruptStream("decoded transformed segment length mismatch".into()));
        }
        if !biject_v2::decode_to_slice(&transformed, dst) {
            return Err(Error::CorruptStream("malformed biject_v2 stream".into()));
        }
        scratch.recycle(transformed);
    } else {
        return Ok(None);
    }
    Ok(Some(crc32(dst)))
}

#[cfg(not(feature = "cl"))]
fn decode_same_length(
    _: &SegmentHeader,
    _: &[u8],
    _: usize,
    _: &mut StreamScratch,
    _: &mut [u8],
) -> Result<Option<u32>> {
    Ok(None)
}

#[cfg(not(feature = "cl"))]
fn decode_untransformed(
    _: &SegmentHeader,
    _: &[u8],
    _: usize,
    _: &mut StreamScratch,
    _: &mut [u8],
) -> Result<Option<u32>> {
    Ok(None)
}

/// Fully decodes and verifies per-segment and global CRC-32 checksums of a `UZv2` stream without
/// writing output bytes to disk. Reads `reader` to its end, as [`decompress_stream`].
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
    #[cfg(feature = "multi-thread")]
    use std::cell::Cell;
    use std::io::Cursor;

    use uz_transforms::scanner::scan_segment_windowed;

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

    #[cfg(feature = "cl")]
    #[test]
    fn a_turbo_payload_waits_without_its_spare_room() {
        // Half noise: beside the segment, the plan has no room for a second copy of the payload.
        let mut data = pseudo_random(16 * MIB, 3);
        data[8 * MIB..].fill(0);
        let options = ArchiveOptions { tier: Tier::Turbo, level: 1, ..ArchiveOptions::default() };
        let budget = worker_budget_for_tier(Tier::Turbo, 1, 256 * MIB, 16 * MIB);
        let origin = SegmentOrigin::of(&data).unwrap();
        let desc = StreamDescriptor::generic(StreamKind::Generic);
        let seg = code_segment(
            data,
            desc,
            0,
            origin,
            &options,
            budget,
            &SpareThreads::new(0),
            None,
            None,
            None,
            false,
        )
        .unwrap();
        let (room, used) = (seg.payload.capacity(), seg.payload.len());
        assert!(used > 8 * MIB && used < 9 * MIB, "{used}");
        assert!(room - used <= room / 64, "{used} bytes keep {room}");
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
            let info = compress_with(
                &mut &data[..],
                &mut archive,
                &options(threads),
                &enc,
                CorePreference::default(),
                None,
            )
            .unwrap();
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
        let info = compress_with(
            &mut &data[..],
            &mut sink,
            opts,
            &spare,
            CorePreference::default(),
            None,
        )
        .unwrap();
        assert_eq!(free_slack(&spare), 0, "memory lent after the last segment");
        let one_thread = ArchiveOptions { threads: 1, ..opts.clone() };
        assert!(encode_bytes(data, &one_thread).0 == sink.out, "the bytes depend on the threads");
        let mut restored = Vec::new();
        decompress_stream(&mut &sink.out[..], &mut restored, opts.max_mem_bytes, 0).unwrap();
        assert!(restored == data);
        (sink.free, info)
    }

    /// Turbo options whose ceiling holds exactly `slots` workers and their pipeline: nothing is
    /// left for a helper while every slot has a segment. Also returns the budget of a worker. Level 9
    /// takes a dense tree only where it costs no worker, so its slots have the budget without.
    #[cfg(all(feature = "cl", feature = "multi-thread"))]
    fn full_house_opts(level: i32, seg: usize, slots: usize) -> (ArchiveOptions, usize) {
        let budget = if level == 9 {
            uz_models::cl::encode_worker_bytes(level, seg)
        } else {
            worker_budget_for_tier(Tier::Turbo, level, usize::MAX / 2, seg)
        };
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
        let (opts, budget) = full_house_opts(6, seg, slots);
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
        // Two workers of level 5 stay below the memory a shared dictionary asks for.
        let (house, budget) = full_house_opts(6, seg, slots);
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
        // The helpers of four workers leave room for four segments behind a slow one, those of
        // eight take all there is.
        for (slots, more) in [(5, 4), (9, 0)] {
            // The workers that are left, and four helpers.
            if threads < slots - 1 + 4 {
                continue;
            }
            let lent = |coded: usize, stored: usize, seg: usize, threads: usize| {
                // Level 6 has 256 KiB blocks, so a MiB holds four and half a MiB only two.
                let (house, budget) = full_house_opts(6, seg, slots);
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
            assert_eq!(free, budget - MIB - more * waiting_room(MIB), "{slots} slots, more segments");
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
                let (mut pending, mut eof, mut lens) = (Pending::default(), false, Vec::new());
                while let Some(segment) = read_next_segment(&mut input, &mut pending, &mut eof, window, &mut Vec::new()).unwrap() {
                    let room = segment.bytes.capacity().max(pending.bytes.capacity());
                    assert!(room <= window + 1, "{room} B for a window of {window} B, {step} B at once");
                    lens.push(segment.cut);
                }
                assert_eq!(lens, [window, window, window, window / 3]);
            }
        }
    }

    /// The segments of `data`, each with the scan of the window it was cut from: what a single
    /// thread gets that cuts and classifies in turn.
    fn serial_scan(mut data: &[u8], window: usize) -> Vec<(Vec<u8>, ScanResult)> {
        let mut segments = Vec::new();
        while !data.is_empty() {
            let scan = scan_segment_windowed(&data[..data.len().min(window + 1)], window);
            let (segment, rest) = data.split_at(scan.recommended_cut);
            segments.push((segment.to_vec(), scan));
            data = rest;
        }
        segments
    }

    /// The segments of `reader`, as the workers get them.
    fn read_segments<R: Read>(reader: &mut R, window: usize) -> Result<Vec<(Vec<u8>, ScanResult)>> {
        let (mut pending, mut eof, mut segments) = (Pending::default(), false, Vec::new());
        while let Some(segment) = read_next_segment(reader, &mut pending, &mut eof, window, &mut Vec::new())? {
            segments.push(segment.classify());
        }
        Ok(segments)
    }

    /// Noise without a line end: nothing cuts it before the window.
    fn noise(len: usize, seed: u64) -> Vec<u8> {
        pseudo_random(len, seed).iter().map(|&b| if b == b'\n' { 0 } else { b }).collect()
    }

    /// Windows of another kind than the segment cut from them: a short line before noise, then
    /// pages before noise. Plain pages follow, and a short last segment.
    fn windows_unlike_their_segments(window: usize) -> Vec<u8> {
        let pages = sample_xml(3 * window / 170);
        let mut data = b"short line\n".to_vec();
        data.extend(noise(window, 1));
        data.extend_from_slice(&pages[..window / 2]);
        data.extend(noise(window, 2));
        data.extend_from_slice(&pages);
        data
    }

    /// Tiers of this build, with and without the dictionary lookahead.
    fn enabled_levels() -> Vec<(Tier, i32)> {
        let mut levels = Vec::new();
        if cfg!(feature = "cl") {
            levels.extend([1, 3, 4, 9].map(|level| (Tier::Turbo, level)));
        }
        if cfg!(feature = "cb") {
            levels.push((Tier::Balanced, 9));
        }
        if cfg!(feature = "cc") {
            levels.push((Tier::High, 3));
        }
        levels
    }

    /// Every segment is coded as the kind of the whole window it was cut from, as by a single
    /// thread that cuts and classifies in turn. The archive is the same at every thread count.
    #[test]
    fn archives_keep_the_kind_of_each_window_at_every_thread_count() {
        let window = 64 << 10;
        let data = windows_unlike_their_segments(window);
        let expected = serial_scan(&data, window);
        let alone = |raw: &[u8]| scan_segment_windowed(raw, window).kind;
        let unlike = expected.iter().filter(|(raw, scan)| alone(raw) != scan.kind).count();
        assert!(unlike >= 2, "{unlike} segments of another kind than their window");

        for (tier, level) in enabled_levels() {
            let opts = |threads| ArchiveOptions {
                tier,
                level,
                max_mem_bytes: 256 * MIB,
                segment_bytes: window,
                threads,
                ..ArchiveOptions::default()
            };
            let (one, info) = encode_bytes(&data, &opts(1));
            assert_eq!(info.flags & ARCHIVE_FLAG_SHARED_DICT, 0, "{tier:?} L{level}");
            let (_, records) = extract_segment_records(&one);
            assert_eq!(records.len(), expected.len(), "{tier:?} L{level}");
            let budget = encode_schedule(&opts(1)).1;
            for (i, (record, (raw, scan))) in records.iter().zip(&expected).enumerate() {
                let spare = SpareThreads::new(0);
                let coded =
                    encode_one_segment(raw.clone(), *scan, false, &opts(1), budget, &spare, None, None, None).unwrap();
                assert!(*record == (coded.header, coded.payload), "{tier:?} L{level}, segment {i}");
            }
            for threads in [2, 4, 8, 22] {
                assert!(encode_bytes(&data, &opts(threads)).0 == one, "{tier:?} L{level}, {threads} threads");
            }
            let mut restored = Vec::new();
            decompress_stream(&mut &one[..], &mut restored, 256 * MIB, 4).unwrap();
            assert!(restored == data, "{tier:?} L{level}");
        }
    }

    /// Gives at most `step` bytes at once, and is interrupted before every read. When asked to,
    /// it fails once after its data, then looks like the end of the input.
    struct Choppy<'a> {
        data: &'a [u8],
        step: usize,
        interrupted: bool,
        fails: bool,
    }

    impl Read for Choppy<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.interrupted = !self.interrupted;
            if self.interrupted {
                return Err(io::ErrorKind::Interrupted.into());
            }
            if self.data.is_empty() && std::mem::take(&mut self.fails) {
                return Err(io::Error::other("unreadable"));
            }
            let (now, later) = self.data.split_at(buf.len().min(self.step).min(self.data.len()));
            buf[..now.len()].copy_from_slice(now);
            self.data = later;
            Ok(now.len())
        }
    }

    #[test]
    fn segments_do_not_depend_on_how_the_input_is_read() {
        let data = windows_unlike_their_segments(64 << 10);
        for window in [1000, 64 << 10, 100_000, MIB] {
            let expected = serial_scan(&data, window);
            for step in [1, 999, 4096, 64 << 10, usize::MAX] {
                let mut input = Choppy { data: &data, step, interrupted: false, fails: false };
                let segments = read_segments(&mut input, window).unwrap();
                assert!(segments == expected, "window of {window} B, {step} B at once");
            }
        }
    }

    /// A read error is returned as it is, wherever it comes, and not taken for the end of the
    /// input. What was read before it is kept.
    #[test]
    fn a_read_error_is_not_the_end_of_the_input() {
        let window = 64 << 10;
        let data = windows_unlike_their_segments(window);
        let unreadable = |err: &Error| matches!(err, Error::Io(e) if e.to_string() == "unreadable");
        for len in [0, 1, 100, window, window + 1, 2 * window + 77, 4 * window] {
            for step in [1, 4096, usize::MAX] {
                let broken = || Choppy { data: &data[..len], step, interrupted: false, fails: true };
                let mut pending = Vec::new();
                let err = fill_pending(&mut broken(), &mut pending, len + 1).unwrap_err();
                assert!(unreadable(&err) && pending == data[..len], "{len} B, {step} B at once: {err:?}");
                for (tier, level) in enabled_levels() {
                    for threads in [1, 4] {
                        let opts = ArchiveOptions {
                            tier,
                            level,
                            segment_bytes: window,
                            threads,
                            ..ArchiveOptions::default()
                        };
                        let err = compress_stream(&mut broken(), &mut Vec::new(), &opts).unwrap_err();
                        assert!(unreadable(&err), "{tier:?} L{level}, {threads} threads, {len} B: {err:?}");
                    }
                }
            }
        }
    }

    /// The buffer of the last segment is not grown for input that is not there: where it is full
    /// at the end of the input, it stays as it is.
    #[test]
    fn the_last_segment_takes_no_room_for_missing_input() {
        let one_read = 64 << 10;
        for len in [1, 999, one_read, one_read + 1, 2 * one_read, 4 * one_read, 5 * one_read] {
            for step in [1000, one_read, usize::MAX] {
                let data = vec![b'x'; len];
                let mut input = Choppy { data: &data, step, interrupted: false, fails: false };
                let segments = read_segments(&mut input, 4 * MIB).unwrap();
                let [(raw, _)] = &segments[..] else { panic!("{} segments", segments.len()) };
                // With whole reads, each doubling ends where one of these inputs does.
                let doubled = step >= one_read && [one_read, 2 * one_read, 4 * one_read].contains(&len);
                let most = if doubled { len } else { (2 * len).max(len + one_read) };
                assert!(raw.capacity() <= most, "{len} B, {step} B at once: room for {}", raw.capacity());
            }
        }
    }

    /// A segment waits for its worker with the whole window it was cut from, in the buffer it
    /// keeps anyway, and is classified on all of it. A line end early in noise cuts eleven bytes:
    /// stored like the noise around them, though on their own they are not high entropy.
    #[test]
    fn a_cut_segment_is_classified_on_its_whole_window() {
        let window = 64 << 10;
        let mut data = noise(window + 1, 9);
        data[10] = b'\n';
        let (mut pending, mut eof) = (Pending::default(), false);
        let segment = read_next_segment(&mut &data[..], &mut pending, &mut eof, window, &mut Vec::new()).unwrap().unwrap();
        assert_eq!(segment.cut, 11);
        // The next segment has its own copy of the bytes past the cut.
        assert!(segment.bytes == data && pending.bytes == data[11..]);
        assert_eq!(classify_window(&data[..11], 11).kind, StreamKind::Generic);

        let buffer = (segment.bytes.as_ptr(), segment.bytes.capacity());
        let (raw, scan) = segment.classify();
        assert_eq!(scan, scan_segment_windowed(&data, window));
        assert!(scan.is_high_entropy && scan.kind == StreamKind::HighEntropyRaw, "{scan:?}");
        assert!(raw == data[..11]);
        assert_eq!((raw.as_ptr(), raw.capacity()), buffer);
    }

    /// A TAR entry with this content.
    fn tar_member(name: &str, body: &[u8]) -> Vec<u8> {
        let mut header = [0u8; 512];
        header[..name.len()].copy_from_slice(name.as_bytes());
        header[124..135].copy_from_slice(format!("{:011o}", body.len()).as_bytes());
        header[156] = b'0';
        header[148..156].fill(b' ');
        let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        header[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
        let mut out = [&header[..], body].concat();
        out.resize(out.len().next_multiple_of(512), 0);
        out
    }

    /// Bytes below `values`, each as likely, with no structure.
    fn even_bytes(len: usize, values: u64, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) % values) as u8
            })
            .collect()
    }

    /// Exp cl-l58-pareto-respacing: a large member with nothing of the one before starts a segment,
    /// and one that repeats some of it stays with it.
    #[cfg(feature = "cl")]
    #[test]
    fn a_tar_is_cut_between_unrelated_members() {
        let text = |seed| even_bytes(CUT_MEMBER, 20, seed).iter().map(|b| b'a' + b).collect::<Vec<_>>();
        let records = even_bytes(CUT_MEMBER + 700, 7, 3);
        let mut copy = text(1);
        copy[CUT_MEMBER / 10..].copy_from_slice(&text(2)[CUT_MEMBER / 10..]);
        let small = tar_member("small", &records[..5000]);
        let [first, near, far] =
            [("first", &text(1)), ("near", &copy), ("far", &records)].map(|(name, body)| tar_member(name, body));
        let mut tar = [&small[..], &first, &near, &small, &far, &small].concat();
        tar.resize(tar.len() + 1024, 0);
        let head = small.len() + first.len() + near.len() + small.len();
        assert_eq!(content_cuts(&tar, Some(0), CutRule::Unrelated), [head]);
        // A member that starts at the end of a window starts the next segment, unless its header is
        // cut off as well.
        assert_eq!(content_cuts(&tar[..head + 512], Some(0), CutRule::Unrelated), [head]);
        assert_eq!(content_cuts(&tar[..head + 511], Some(0), CutRule::Unrelated), []);
        assert_eq!(content_cuts(&tar[..head], Some(0), CutRule::Unrelated), []);
        assert_eq!(content_cuts(&tar[1..], Some(0), CutRule::Unrelated), []);
        assert_eq!(content_cuts(&[], Some(0), CutRule::Unrelated), []);

        let mut last: Option<Vec<u8>> = None;
        for (level, threads) in [(5, 1), (5, 4), (4, 1), (3, 1), (2, 1)] {
            let options = ArchiveOptions {
                tier: Tier::Turbo,
                level,
                threads,
                segment_bytes: 64 * MIB,
                max_mem_bytes: 1024 * MIB,
                ..Default::default()
            };
            let mut archive = Vec::new();
            let info = compress_stream(&mut &tar[..], &mut archive, &options).unwrap();
            let lens: Vec<_> = info.segments.iter().map(|s| s.orig_len as usize).collect();
            // Levels 1 and 2 take what fills a segment; levels 3 to 9 cut between unrelated members.
            assert_eq!(lens, if level == 2 { vec![tar.len()] } else { vec![head, tar.len() - head] });
            let mut out = Vec::new();
            decompress_stream(&mut &archive[..], &mut out, options.max_mem_bytes, threads).unwrap();
            assert!(out == tar, "level {level}, {threads} threads");
            if level == 5 {
                assert!(last.replace(archive.clone()).is_none_or(|last| last == archive), "threads change the archive");
            }
        }
    }

    /// Headers that lie about their size, or whose size is none, end the search.
    #[test]
    fn broken_tar_headers_do_not_cut() {
        let body = even_bytes(CUT_MEMBER, 200, 5);
        let member = tar_member("a", &body);
        let with_size = |size: &[u8]| {
            let mut header = tar_member("b", &[]);
            header[124..124 + size.len()].copy_from_slice(size);
            header[148..156].fill(b' ');
            let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
            header[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
            header
        };
        for size in [&b"777777777777"[..], b"99999999999\0", &[0xFF; 12], &[0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]] {
            let tar = [&member[..], &with_size(size), &body[..300_000]].concat();
            let cuts = content_cuts(&tar, Some(0), CutRule::Unrelated);
            assert!(cuts.iter().sum::<usize>() < tar.len(), "{size:?}: {cuts:?}");
            assert!(cuts.is_empty() || cuts == [member.len()], "{size:?}: {cuts:?}");
        }
        let mut damaged = [&member[..], &member].concat();
        damaged[member.len() + 3] ^= 1;
        assert_eq!(content_cuts(&damaged, Some(0), CutRule::Unrelated), []);
    }

    /// A member that comes close to noise was coded with the members around it. On its own it must
    /// not be stored: each part of this one has 200 of the 256 values, and Parquet files leave more.
    #[cfg(feature = "cl")]
    #[test]
    fn a_member_close_to_noise_is_still_coded() {
        let text = even_bytes(CUT_MEMBER, 20, 1);
        let mut near_noise = even_bytes(CUT_MEMBER, 200, 2);
        for (part, bytes) in near_noise.chunks_mut(128 << 10).enumerate() {
            bytes.iter_mut().for_each(|b| *b = b.wrapping_add(part as u8 * 16));
        }
        assert!(classify_window(&near_noise, near_noise.len()).is_high_entropy);
        let tar = [tar_member("text", &text), tar_member("dense", &near_noise)].concat();
        let options = ArchiveOptions {
            tier: Tier::Turbo,
            level: 5,
            segment_bytes: 64 * MIB,
            max_mem_bytes: 1024 * MIB,
            ..Default::default()
        };
        let info = compress_stream(&mut &tar[..], &mut Vec::new(), &options).unwrap();
        assert_eq!(info.segments.len(), 2);
        assert!(info.segments.iter().all(|s| s.flags & SEG_FLAG_BYPASS_STORE == 0));
        assert!(info.segments[1].stored_len < info.segments[1].orig_len);
    }

    /// Truly incompressible members split out by `content_cuts` still lose upfront bypass so
    /// near-noise members (like Parquet) can compress, but must fall back to `SEG_FLAG_BYPASS_STORE`
    /// once coding fails to shrink them, saving header/codec overhead, keeping the direct-CRC decode
    /// fast path, and strictly honoring `--no-bypass` (`bypass_high_entropy: false`).
    #[cfg(feature = "cl")]
    #[test]
    fn incompressible_content_cut_tar_members_restore_bypass_store() {
        let text = even_bytes(CUT_MEMBER, 20, 11);
        let noise_mid = pseudo_random(CUT_MEMBER, 0x82_01);
        let noise_tail = pseudo_random(CUT_MEMBER, 0x82_02);
        assert!(classify_window(&noise_mid, noise_mid.len()).is_high_entropy);
        assert!(classify_window(&noise_tail, noise_tail.len()).is_high_entropy);
        // Three members: compressible text, a mid-TAR content-cut noise member (`by_content`), and
        // a trailing noise member (`after_cut`), covering both lookahead and post-lookahead paths.
        let tar = [
            tar_member("text", &text),
            tar_member("noise_a", &noise_mid),
            tar_member("noise_b", &noise_tail),
        ]
        .concat();

        for level in [5, 6] {
            let opts = |threads, bypass| ArchiveOptions {
                tier: Tier::Turbo,
                level,
                segment_bytes: 64 * MIB,
                max_mem_bytes: 1024 * MIB,
                threads,
                write_index: true,
                bypass_high_entropy: bypass,
            };

            let mut arc_1t = Vec::new();
            let info_1t = compress_stream(&mut &tar[..], &mut arc_1t, &opts(1, true)).unwrap();
            let mut arc_4t = Vec::new();
            let info_4t = compress_stream(&mut &tar[..], &mut arc_4t, &opts(4, true)).unwrap();
            assert!(arc_1t == arc_4t, "L{level}: 1T != 4T");
            assert_eq!(info_1t, info_4t);
            assert_eq!(info_1t.segments.len(), 3, "L{level}: expected 3 content-cut segments");

            // Member 0 (text) stays coded; members 1 and 2 fall back to SEG_FLAG_BYPASS_STORE.
            assert_eq!(info_1t.segments[0].flags & SEG_FLAG_BYPASS_STORE, 0);
            assert!(info_1t.segments[0].stored_len < info_1t.segments[0].orig_len);
            for idx in [1usize, 2] {
                let seg = &info_1t.segments[idx];
                assert_ne!(
                    seg.flags & SEG_FLAG_BYPASS_STORE,
                    0,
                    "L{level} seg {idx}: expected SEG_FLAG_BYPASS_STORE"
                );
                assert_eq!(seg.stored_len, seg.orig_len, "L{level} seg {idx}: bypass stored_len != orig_len");
                assert_eq!(seg.kind, StreamKind::HighEntropyRaw, "L{level} seg {idx}: kind");
            }

            // StreamScratch reuse matches bit-exact and exercises direct-CRC decode_slice.
            let mut scratch = StreamScratch::new();
            let mut arc_reused = Vec::new();
            compress_stream_reusing(&mut &tar[..], &mut arc_reused, &opts(1, true), &mut scratch).unwrap();
            assert!(arc_reused == arc_1t, "L{level}: StreamScratch changed archive bytes");
            let mut out_slice = vec![0u8; tar.len()];
            let slice_info = decompress_slice(&arc_1t, &mut out_slice, 1024 * MIB, &mut scratch).unwrap();
            assert_eq!(slice_info, info_1t);
            assert!(out_slice == tar, "L{level}: decompress_slice mismatch");

            let mut out_stream = Vec::new();
            decompress_stream(&mut &arc_1t[..], &mut out_stream, 1024 * MIB, 4).unwrap();
            assert!(out_stream == tar, "L{level}: decompress_stream mismatch");

            // `--no-bypass` (`bypass_high_entropy: false`) must strictly disable fallback.
            let mut arc_no_bypass = Vec::new();
            let info_no_bypass =
                compress_stream(&mut &tar[..], &mut arc_no_bypass, &opts(1, false)).unwrap();
            assert_eq!(info_no_bypass.segments.len(), 3);
            assert!(
                info_no_bypass.segments.iter().all(|s| s.flags & SEG_FLAG_BYPASS_STORE == 0),
                "L{level}: --no-bypass must never emit SEG_FLAG_BYPASS_STORE"
            );
            // Each bypassed segment saves at least the 10-byte codec SegHeader (10..=30 B/seg).
            let saved = arc_no_bypass.len().saturating_sub(arc_1t.len());
            assert!(
                (20..=60).contains(&saved),
                "L{level}: expected 20..=60 B saved across 2 bypass segments, got {saved} B"
            );
            let mut out_nb = Vec::new();
            decompress_stream(&mut &arc_no_bypass[..], &mut out_nb, 1024 * MIB, 1).unwrap();
            assert!(out_nb == tar, "L{level}: --no-bypass decode mismatch");
        }
    }

    /// Letters, each as likely: members of two seeds share no string, but all their statistics.
    fn letters(len: usize, seed: u64) -> Vec<u8> {
        even_bytes(len, 20, seed).iter().map(|b| b'a' + b).collect()
    }

    /// The levels of Balanced and High that the TAR cut tests code with.
    #[cfg(any(feature = "cb", feature = "cc"))]
    fn slow_tiers() -> Vec<(Tier, i32)> {
        let mut tiers = Vec::new();
        if cfg!(feature = "cb") {
            tiers.extend([(Tier::Balanced, 1), (Tier::Balanced, 9)]);
        }
        if cfg!(feature = "cc") {
            tiers.extend([(Tier::High, 1)]);
        }
        tiers
    }

    /// Codes `tar` on one and on four threads, or only on four with `--no-bypass`, and checks both and
    /// what they decode to. Returns what the archive holds and its length.
    #[cfg(any(feature = "cb", feature = "cc"))]
    fn code_tar(tar: &[u8], tier: Tier, level: i32, segment_bytes: usize, bypass: bool) -> (ArchiveInfo, usize) {
        let mut last: Option<(ArchiveInfo, Vec<u8>)> = None;
        for threads in if bypass { vec![1, 4] } else { vec![4] } {
            let options = ArchiveOptions {
                tier,
                level,
                threads,
                segment_bytes,
                max_mem_bytes: 1024 * MIB,
                bypass_high_entropy: bypass,
                ..Default::default()
            };
            let mut archive = Vec::new();
            let info = compress_stream(&mut &tar[..], &mut archive, &options).unwrap();
            let mut out = Vec::new();
            decompress_stream(&mut &archive[..], &mut out, options.max_mem_bytes, threads).unwrap();
            assert!(out == tar, "{tier:?} {level}, {threads} threads");
            if let Some((_, last)) = &last {
                assert!(*last == archive, "{tier:?} {level}: threads change the archive");
            }
            last = Some((info, archive));
        }
        let (info, archive) = last.unwrap();
        (info, archive.len())
    }

    #[cfg(any(feature = "cb", feature = "cc"))]
    fn segment_lens(info: &ArchiveInfo) -> Vec<usize> {
        info.segments.iter().map(|s| s.orig_len as usize).collect()
    }

    /// Exp uz-106-content-cuts-bh: Balanced and High cut between members that differ, and keep two of
    /// the same sort together although these share no string.
    #[cfg(any(feature = "cb", feature = "cc"))]
    #[test]
    fn balanced_and_high_cut_only_between_members_that_differ() {
        let text = tar_member("text", &letters(CUT_MEMBER, 1));
        let alike = tar_member("alike", &letters(CUT_MEMBER, 2));
        let records = tar_member("records", &even_bytes(CUT_MEMBER, 7, 3));
        let tar = [&text[..], &alike, &records].concat();
        let head = text.len() + alike.len();
        assert_eq!(content_cuts(&tar, Some(0), CutRule::Unrelated), [text.len(), alike.len()]);
        for least in [CUT_DIVERGENCE_BALANCED, CUT_DIVERGENCE_HIGH] {
            assert_eq!(content_cuts(&tar, Some(0), CutRule::Divergent(least)), [head]);
            assert_eq!(content_cuts(&tar, None, CutRule::Divergent(least)), []);
        }
        for (tier, level) in slow_tiers() {
            let (info, _) = code_tar(&tar, tier, level, 64 * MIB, true);
            assert_eq!(segment_lens(&info), [head, records.len()], "{tier:?} {level}");
            let (info, _) = code_tar(&tar[..head], tier, level, 64 * MIB, true);
            assert_eq!(segment_lens(&info), [head], "{tier:?} {level}");
        }
    }

    /// High takes members apart that Balanced already does only where they differ more.
    #[test]
    fn balanced_and_high_differ_in_what_they_cut() {
        // Half of the second member's bytes are other values: 0.15 bit a byte.
        let mixed: Vec<u8> = letters(CUT_MEMBER, 2)
            .into_iter()
            .enumerate()
            .map(|(at, b)| if at % 5 < 2 { b - 32 } else { b })
            .collect();
        let first = tar_member("a", &letters(CUT_MEMBER, 1));
        let tar = [&first[..], &tar_member("b", &mixed)].concat();
        let [a, b] = [&tar[..first.len()], &tar[first.len()..]].map(byte_histogram);
        let divergence = histogram_divergence(&a, &b);
        assert!((CUT_DIVERGENCE_BALANCED..CUT_DIVERGENCE_HIGH).contains(&divergence), "{divergence}");
        let cuts = |tier| {
            let options = ArchiveOptions { tier, level: 5, ..Default::default() };
            CutRule::for_options(&options).map(|rule| content_cuts(&tar, Some(0), rule).len())
        };
        assert_eq!([Tier::Turbo, Tier::Balanced, Tier::High, Tier::UltraCm].map(cuts), [Some(1), Some(1), Some(0), None]);
        let turbo_3 = ArchiveOptions { tier: Tier::Turbo, level: 3, ..Default::default() };
        assert_eq!(
            CutRule::for_options(&turbo_3).map(|rule| content_cuts(&tar, Some(0), rule).len()),
            Some(1)
        );
        let turbo_2 = ArchiveOptions { tier: Tier::Turbo, level: 2, ..Default::default() };
        assert!(CutRule::for_options(&turbo_2).is_none());
    }

    /// A member that begins after the first window starts a segment too: the headers are followed from
    /// one window to the next. Turbo looks at windows that begin at a header only.
    #[cfg(any(feature = "cb", feature = "cc"))]
    #[test]
    fn balanced_and_high_cut_in_the_middle_of_a_member() {
        let window = 4 * MIB;
        let text = tar_member("text", &letters(5 * MIB, 1));
        let records = tar_member("records", &even_bytes(5 * MIB, 7, 3));
        let alike = tar_member("alike", &even_bytes(CUT_MEMBER, 7, 4));
        let tar = [&text[..], &records, &alike].concat();
        let rule = CutRule::Divergent(CUT_DIVERGENCE_HIGH);
        let rest = &tar[window..2 * window];
        assert_eq!(tar_header_from(&tar[..window], Some(0), window), Some(text.len() - window));
        assert_eq!(content_cuts(rest, Some(text.len() - window), rule), [text.len() - window]);
        assert_eq!(content_cuts(rest, Some(text.len() - window), CutRule::Unrelated), []);
        assert_eq!(content_cuts(rest, None, rule), []);
        // Garbage where a header should be ends the search.
        assert_eq!(content_cuts(rest, Some(text.len() - window + 512), rule), []);
        // Texts of a kind stay in one segment here, however much they differ.
        let upper = tar_member("upper", &letters(CUT_MEMBER, 5).to_ascii_uppercase());
        let texts = [&text[window..], &upper].concat();
        assert_eq!(content_cuts(&texts, Some(text.len() - window), rule), []);

        for (tier, level) in slow_tiers() {
            let (info, _) = code_tar(&tar, tier, level, window, true);
            let lens = segment_lens(&info);
            let starts: Vec<usize> = lens.iter().scan(0, |at, len| Some(std::mem::replace(at, *at + len))).collect();
            assert!(starts.contains(&text.len()), "{tier:?} {level}: {lens:?}");
            assert!(!starts.contains(&(text.len() + records.len())), "{tier:?} {level}: {lens:?}");
        }
    }

    /// A member of pure noise is stored without a run of the codec, unless `--no-bypass` asks for it.
    /// One that only comes close is coded, and so are the small members behind the noise.
    #[cfg(any(feature = "cb", feature = "cc"))]
    #[test]
    fn balanced_and_high_store_noise_that_was_cut_out() {
        let text = tar_member("text", &letters(CUT_MEMBER, 1));
        let noise = tar_member("noise", &pseudo_random(CUT_MEMBER, 0x106));
        // As a Parquet file: packed pages, and one that is not.
        let dense = tar_member("dense", &[pseudo_random(CUT_MEMBER, 2), letters(200_000, 3)].concat());
        let small = tar_member("small", &letters(8000, 9));

        let cut = |bytes: Vec<u8>| CutSegment { cut: bytes.len(), window: bytes.len(), bytes, by_content: true };
        for (member, upfront) in [(noise.clone(), true), (dense.clone(), false), ([&noise[..], &small].concat(), false)] {
            for tier in [Tier::Turbo, Tier::Balanced, Tier::High] {
                let (_, scan, deferred) = cut(member.clone()).classify_for_encode(tier);
                let upfront = upfront && tier != Tier::Turbo;
                assert_eq!((scan.is_high_entropy, deferred), (upfront, !upfront), "{tier:?}");
            }
        }

        let tar = [&text[..], &noise, &text, &dense].concat();
        for (tier, level) in slow_tiers().into_iter().filter(|&(_, level)| level == 1) {
            let (info, len) = code_tar(&tar, tier, level, 64 * MIB, true);
            assert_eq!(segment_lens(&info), [text.len(), noise.len(), text.len(), dense.len()], "{tier:?} {level}");
            let stored: Vec<_> = info.segments.iter().map(|s| s.flags & SEG_FLAG_BYPASS_STORE != 0).collect();
            assert_eq!(stored, [false, true, false, false], "{tier:?} {level}");
            assert_eq!(info.segments[1].kind, StreamKind::HighEntropyRaw);
            assert!(info.segments[3].stored_len < info.segments[3].orig_len);

            let (info, coded_len) = code_tar(&tar, tier, level, 64 * MIB, false);
            assert!(info.segments.iter().all(|s| s.flags & SEG_FLAG_BYPASS_STORE == 0), "{tier:?} {level}");
            assert!(len.abs_diff(coded_len) < 1024, "{tier:?} {level}: {len} and {coded_len}");
        }
    }

    /// Even without `content_cuts`, a `>= 4 KiB` segment that evades upfront `HighEntropyRaw`
    /// classification yet fails to compress falls back to `SEG_FLAG_BYPASS_STORE` when bypass is
    /// enabled, while respecting `--no-bypass` and leaving tiny `< 4 KiB` segments untouched.
    #[test]
    fn incompressible_non_high_entropy_segment_falls_back_to_bypass_store() {
        // 4 KiB uniform random over 237 byte values: order-0 entropy (~7.85-7.89 bits/byte) stays
        // below the scanner's 7.90 b/B upfront `HighEntropyRaw` threshold, while table + SegHeader
        // overhead exceeds the <= 57 B theoretical entropy slack so both CL and CB cannot shrink it.
        let mut seed = 0x82_03u64;
        let mut data = Vec::with_capacity(MIN_BYPASS_FALLBACK_BYTES);
        while data.len() < MIN_BYPASS_FALLBACK_BYTES {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (seed >> 56) as u8;
            if b < 237 {
                data.push(b);
            }
        }
        assert!(
            !classify_window(&data, data.len()).is_high_entropy,
            "test fixture must evade upfront HighEntropyRaw"
        );

        let tiers: &[(Tier, i32)] = &[
            #[cfg(feature = "cl")]
            (Tier::Turbo, 1),
            #[cfg(feature = "cb")]
            (Tier::Balanced, 6),
        ];
        for &(tier, level) in tiers {
            let opts = |bypass| ArchiveOptions {
                tier,
                level,
                segment_bytes: 256 << 10,
                max_mem_bytes: 256 * MIB,
                threads: 1,
                write_index: true,
                bypass_high_entropy: bypass,
            };
            let mut arc_bypass = Vec::new();
            let info_bypass = compress_stream(&mut &data[..], &mut arc_bypass, &opts(true)).unwrap();
            assert_eq!(info_bypass.segments.len(), 1);
            assert_ne!(
                info_bypass.segments[0].flags & SEG_FLAG_BYPASS_STORE,
                0,
                "{tier:?} L{level}: expected post-coding bypass fallback"
            );
            assert_eq!(info_bypass.segments[0].stored_len as usize, data.len());

            let mut arc_nb = Vec::new();
            let info_nb = compress_stream(&mut &data[..], &mut arc_nb, &opts(false)).unwrap();
            assert_eq!(info_nb.segments[0].flags & SEG_FLAG_BYPASS_STORE, 0);
            assert!(
                arc_bypass.len() + 10 <= arc_nb.len(),
                "{tier:?} L{level}: expected >= 10 B savings ({} vs {})",
                arc_bypass.len(),
                arc_nb.len()
            );

            let mut restored = Vec::new();
            decompress_stream(&mut &arc_bypass[..], &mut restored, 256 * MIB, 1).unwrap();
            assert!(restored == data, "{tier:?} L{level}: roundtrip mismatch");

            // Tiny `< 4 KiB` segments stay coded to preserve golden-archive invariants.
            let tiny = b"x";
            let info_tiny = compress_stream(&mut &tiny[..], &mut Vec::new(), &opts(true)).unwrap();
            assert_eq!(info_tiny.segments[0].flags & SEG_FLAG_BYPASS_STORE, 0);
        }
    }

    /// A page whose line ends one byte past the window is cut after that byte. The byte belongs
    /// to the segment, not to the window that is classified.
    #[test]
    fn a_page_end_one_byte_past_the_window_stays_in_its_segment() {
        let data = sample_xml(40);
        let window = data[..data.len() / 2].windows(8).rposition(|w| w == b"</page>\n").unwrap() + 7;
        let (mut pending, mut eof) = (Pending::default(), false);
        let segment = read_next_segment(&mut &data[..], &mut pending, &mut eof, window, &mut Vec::new()).unwrap().unwrap();
        assert_eq!((segment.cut, segment.bytes.len(), pending.bytes.len()), (window + 1, window + 1, 0));
        let (raw, scan) = segment.classify();
        assert!(raw == data[..window + 1]);
        assert_eq!(scan, scan_segment_windowed(&data, window));
        assert!(read_segments(&mut &data[..], window).unwrap() == serial_scan(&data, window));
    }

    /// Most memory a segment holds while it waits: its window, and what a transform or the spare
    /// room of a payload may add.
    const fn waiting_room(seg: usize) -> usize {
        seg + seg / 64 + (64 << 10)
    }

    /// What the running workers need, what waits outside them and what the helpers may take fit
    /// the ceiling together, however many workers are done. And a slot without a segment, or a
    /// worker that makes way for helpers, never leaves them less than a full house does.
    ///
    /// The segments that may wait behind a slower one are counted too. They only take what a
    /// helper for each worker leaves.
    #[test]
    fn turbo_helper_memory_stays_under_the_ceiling() {
        let (mut none, mut all) = (0, 0);
        for level in 1..=9 {
            // Levels 1..=5 start no helper.
            let helper = turbo_helper_bytes(level, usize::MAX);
            assert_eq!(helper.is_some(), level >= 6, "L{level}");
            let helper = helper.unwrap_or(0);
            for seg in [64 << 10, 256 << 10, MIB, 4 * MIB, 16 * MIB, 64 * MIB, 128 * MIB, 256 * MIB] {
                for max_mem in [64, 100, 256, 512, 900, 1500, 2048, 3000, 4096, 5000, 8000, 20_000].map(|m| m * MIB) {
                    let budget = worker_budget_for_tier(Tier::Turbo, level, max_mem, seg);
                    let seg = seg.min(max_segment_window_for_budget(budget));
                    let slots = (max_mem / budget).clamp(1, 16);
                    // A segment in some of the slots, or in every one there is.
                    let houses = (1..=slots).flat_map(|w| [(w, slots), (w, w)]);
                    for ((workers, slots), waiting) in houses.flat_map(|h| [(h, 2), (h, 3), (h, 5)]) {
                        let free = HelperMemory::of_turbo(max_mem, workers, slots, budget, seg, waiting).slack;
                        let (mem, extra) =
                            HelperMemory::with_reorder_room(max_mem, workers, slots, budget, seg, waiting, helper);
                        let at = format!("L{level} under {max_mem} B, {workers} of {slots} slots: {mem:?}, {extra} more");
                        // Nobody waits for a lone worker, nor where every segment has one.
                        assert!(extra <= workers && (extra == 0 || workers > 1 && workers == slots), "{at}");
                        assert!(mem.slack >= free.min(workers * helper), "{at}: the helpers come first");
                        if workers > 1 && workers == slots {
                            none += usize::from(extra == 0);
                            all += usize::from(extra == workers);
                        }
                        let more = extra * waiting_room(seg);
                        let full_house = slots * budget + waiting * seg + more + 4 * MIB;
                        assert!(mem.slack >= max_mem.saturating_sub(full_house), "{at}");
                        let outside = if workers == slots { waiting * seg + more } else { 0 };
                        for done in 0..=workers {
                            // The last payload of a worker that is done: two windows at most.
                            let held = (workers - done) * budget + done * 2 * seg + outside + 4 * MIB;
                            let lent = mem.slack + done * mem.per_worker;
                            assert!(lent + extra == 0 || lent + held <= max_mem, "{at}, {done} done");
                        }
                    }
                }
            }
        }
        assert!(none > 0 && all > 0, "{none} ceilings too tight for one, {all} with room for all");
    }

    /// Room for segments that wait: what the unused memory holds, one for each worker at most.
    /// None under a tight ceiling or beside a lone worker, and no length overflows.
    #[test]
    fn reorder_room_only_takes_unused_memory() {
        for seg in [1, 1000, 64 << 10, 4 * MIB, MAX_SEGMENT_BYTES] {
            let one = waiting_room(seg);
            for workers in [2, 3, 22, 256] {
                for n in 1..=workers {
                    let room = [n * one - 1, n * one].map(|free| reorder_room(free, workers, seg));
                    assert_eq!(room, [n - 1, n], "{workers} workers, windows of {seg} B");
                }
                for free in [(workers + 1) * one, usize::MAX] {
                    assert_eq!(reorder_room(free, workers, seg), workers, "one for each worker");
                }
                assert_eq!(reorder_room(0, workers, seg), 0, "nothing is left");
            }
            for workers in [0, 1] {
                assert_eq!(reorder_room(usize::MAX, workers, seg), 0, "nobody waits for a lone worker");
            }
        }
        assert_eq!(reorder_room(usize::MAX, 22, 0), 0, "no window");
        for seg in [usize::MAX - (64 << 10), usize::MAX] {
            assert_eq!(reorder_room(usize::MAX, usize::MAX, seg), 1, "{seg} B");
            assert_eq!(reorder_room(usize::MAX - 1, usize::MAX, seg), 0, "{seg} B");
        }
    }

    /// A High or Balanced pipeline counts a segment outside the workers for each of them, and one
    /// more. Those that wait behind a slower one are among them, beside all that helpers may take.
    #[cfg(any(feature = "cc", feature = "cb"))]
    #[test]
    fn waiting_segments_stay_within_the_high_and_balanced_bounds() {
        let (mut none, mut all) = (0, 0);
        let mut check = |what: &str, bound: HighFootprint, workers: usize, max_mem: usize, seg: usize| {
            let free = bound.free(workers, max_mem);
            let extra = reorder_room(free, workers, seg);
            let at = format!("{what}, {} MiB, windows of {seg} B, {workers} workers: {extra} more", max_mem / MIB);
            assert!(extra <= workers && (extra == 0 || workers > 1), "{at}");
            if workers <= 1 {
                return;
            }
            none += usize::from(extra == 0);
            all += usize::from(extra == workers);
            assert!(bound.item >= waiting_room(seg), "{at}");
            for done in 0..=workers {
                let running = (workers - done) * bound.per_worker;
                let held = running + (done + 1 + extra) * bound.item + bound.shared;
                assert!(held + free <= max_mem, "{at}, {done} done: {held} B held, {free} B lent");
            }
        };
        for mem in (64..=4096).step_by(32).map(|mib| mib * MIB) {
            for (seg, threads) in [MIB, 4 * MIB, 24 * MIB].into_iter().flat_map(|seg| [2, 4, 22].map(|t| (seg, t))) {
                let hdr = ArchiveHeader {
                    version: CONTAINER_VERSION,
                    flags: 0,
                    max_mem_bytes: mem as u64,
                    default_seg_bytes: seg as u32,
                    total_orig_bytes_hint: None,
                };
                #[cfg(feature = "cb")]
                for level in [5, 9] {
                    let enc = cb_encode_schedule(threads, mem, level, seg);
                    check("Balanced encode", enc.footprint, enc.workers, mem, seg);
                    let dec = CbDecodeSchedule::new(threads, mem, &hdr, level);
                    check("Balanced decode", dec.footprint, dec.workers, mem, seg);
                }
                #[cfg(feature = "cc")]
                for level in [1, 5, 9] {
                    let budget = worker_budget_for_tier(Tier::High, level, mem, seg);
                    let window = seg.min(max_segment_window_for_budget(budget));
                    let enc = high_encode_schedule(threads, mem, budget, level, window);
                    check("High encode", enc.footprint, enc.workers, mem, window);
                    let dec = HighDecodeSchedule::new(threads, mem, &hdr, level);
                    check("High decode", dec.footprint, dec.workers, mem, seg);
                }
            }
        }
        assert!(none > 0 && all > 0, "{none} ceilings too tight for one, {all} with room for all");
    }

    /// Input that counts what is taken from it.
    #[cfg(feature = "multi-thread")]
    struct Metered<'a> {
        data: &'a [u8],
        taken: &'a Cell<usize>,
    }

    #[cfg(feature = "multi-thread")]
    impl Read for Metered<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.data.read(buf)?;
            self.taken.set(self.taken.get() + n);
            Ok(n)
        }
    }

    /// Output that notes, at each write, its length and what was taken from the input by then.
    #[cfg(feature = "multi-thread")]
    struct Noted<'a> {
        out: Vec<u8>,
        taken: &'a Cell<usize>,
        at: Vec<(usize, usize)>,
    }

    #[cfg(feature = "multi-thread")]
    impl Write for Noted<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.at.push((self.out.len(), self.taken.get()));
            self.out.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[cfg(feature = "multi-thread")]
    impl Noted<'_> {
        /// How many segments were read and not written when each one was written, itself included.
        /// `begin` tells where it begins in the input and in the output.
        fn in_flight(&self, begin: impl Iterator<Item = (usize, usize)>) -> Vec<usize> {
            let begin: Vec<_> = begin.collect();
            let read_by = |taken: usize| begin.iter().filter(|(input, _)| *input < taken).count();
            let taken_at = |output: usize| self.at.iter().find(|(len, _)| *len == output).unwrap().1;
            begin.iter().enumerate().map(|(k, (_, output))| read_by(taken_at(*output)) - k).collect()
        }
    }

    /// Compresses `data`, whose segments all fill their window. Also returns the segments in
    /// flight at each write.
    #[cfg(feature = "multi-thread")]
    fn encode_in_flight(data: &[u8], opts: &ArchiveOptions) -> (Vec<u8>, Vec<usize>) {
        let taken = Cell::new(0);
        let mut sink = Noted { out: Vec::new(), taken: &taken, at: Vec::new() };
        let info = compress_stream(&mut Metered { data, taken: &taken }, &mut sink, opts).unwrap();
        // The first byte of a segment is read with the window before.
        let begin = info.segments.iter().map(|s| (s.orig_offset as usize + 1, s.comp_offset as usize));
        let in_flight = sink.in_flight(begin);
        (sink.out, in_flight)
    }

    /// The same when extracting `archive`.
    #[cfg(feature = "multi-thread")]
    fn decode_in_flight(archive: &[u8], max_mem: usize, threads: usize) -> Result<(Vec<u8>, Vec<usize>)> {
        let taken = Cell::new(0);
        let mut sink = Noted { out: Vec::new(), taken: &taken, at: Vec::new() };
        let info = decompress_stream(&mut Metered { data: archive, taken: &taken }, &mut sink, max_mem, threads)?;
        let begin = info.segments.iter().map(|s| (s.comp_offset as usize, s.orig_offset as usize));
        let in_flight = sink.in_flight(begin);
        Ok((sink.out, in_flight))
    }

    /// Words without a line end: they fill their window, and take far longer than noise.
    fn words(len: usize, mut seed: u64) -> Vec<u8> {
        const WORDS: [&str; 12] = [
            "segment", "waits", "behind", "a", "slower", "one", "while", "the", "others", "are", "coded", "order",
        ];
        let mut out = Vec::with_capacity(len + 16);
        while out.len() < len {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            out.extend_from_slice(WORDS[(seed >> 40) as usize % WORDS.len()].as_bytes());
            out.push(b' ');
        }
        out.truncate(len);
        out
    }

    /// The lowest ceiling that gives `workers` workers, and leaves nothing beside them.
    #[cfg(feature = "multi-thread")]
    fn least_ceiling(workers: usize, workers_under: impl Fn(usize) -> usize) -> usize {
        let (mut less, mut enough) = (MIN_MAX_MEM_BYTES, 16_384 * MIB);
        assert!(workers_under(less) < workers && workers_under(enough) >= workers);
        while enough - less > 1 {
            let middle = less + (enough - less) / 2;
            if workers_under(middle) >= workers {
                enough = middle;
            } else {
                less = middle;
            }
        }
        enough
    }

    /// The workers go on behind a slow segment. Where memory is left, one more segment for each
    /// of them is read before the slow one is written. Under a tight ceiling only one is, as ever,
    /// and where a helper for each worker takes what is left.
    #[cfg(feature = "multi-thread")]
    #[test]
    fn segments_wait_behind_a_slow_one_where_memory_is_left() {
        let (seg, workers) = (256 << 10, clamp_workers(4));
        if workers < 2 {
            return;
        }
        let mut data = words(seg, 1);
        data.extend(noise((2 * workers + 4) * seg, 2));
        for (tier, level) in enabled_levels() {
            let opts = |max_mem_bytes, threads| ArchiveOptions {
                tier,
                level,
                max_mem_bytes,
                segment_bytes: seg,
                threads,
                ..ArchiveOptions::default()
            };
            let tight = least_ceiling(workers, |mem| encode_schedule(&opts(mem, workers)).0);
            // The dictionary lookahead reads four segments, whatever the workers.
            let few = (workers + 1).max(4);
            let mut ceilings = vec![(tight, few), (2048 * MIB, 2 * workers + 1)];
            if tier == Tier::Turbo && let Some(helper) = turbo_helper_bytes(level, usize::MAX) {
                ceilings.push((tight + workers * helper, few));
            }
            for (max_mem, most) in ceilings {
                let one = encode_bytes(&data, &opts(max_mem, 1)).0;
                // The others may code the words before the window is full.
                let slow = tier != Tier::Turbo || level >= 6;
                let filled = (0..20).any(|_| {
                    let (archive, in_flight) = encode_in_flight(&data, &opts(max_mem, workers));
                    assert!(archive == one, "{tier:?} L{level}: the bytes depend on the threads");
                    assert_eq!(in_flight.len(), 2 * workers + 5);
                    let over = in_flight.iter().any(|&n| n > most);
                    assert!(!over, "{tier:?} L{level} under {max_mem} B, {most} at most: {in_flight:?}");
                    in_flight[0] == most
                });
                assert!(filled || !slow, "{tier:?} L{level} under {max_mem} B: never {most} in flight");
            }
        }
    }

    /// The same when extracting: a long segment, then short ones that are stored. The buffers that
    /// the Turbo pools keep come first, and eight more segments wait at most, whatever the workers.
    /// Damage behind the slow segment is found.
    ///
    /// Nothing is read behind a segment that is longer than the archive says, nor behind one that
    /// needs the share of a worker: what waits is paid from that share.
    #[cfg(feature = "multi-thread")]
    #[test]
    fn extracted_segments_wait_behind_a_slow_one_where_memory_is_left() {
        for ((tier, level), threads) in enabled_levels().into_iter().flat_map(|l| [(l, 4), (l, 12)]) {
            let workers = clamp_workers(threads);
            if workers < 2 {
                return;
            }
            let room = if tier == Tier::Turbo { workers.min(8) } else { workers };
            let opts = ArchiveOptions {
                tier,
                level,
                segment_bytes: MIB,
                threads: 1,
                write_index: false,
                ..ArchiveOptions::default()
            };
            let slow = words(MIB, 3);
            let (hdr, coded) = extract_segment_records(&encode_bytes(&slow, &opts).0);
            let [(first, payload)] = &coded[..] else { panic!("{} segments", coded.len()) };
            // The slow segment, then `2 * workers + 4` stored ones of about `len` bytes. The first
            // of them is of tier `second`.
            let archive_of = |second: Tier, len: usize| {
                let (mut data, mut archive) = (slow.clone(), Vec::new());
                write_archive_header(&mut archive, &hdr).unwrap();
                write_segment_record(&mut archive, first, payload).unwrap();
                let stored = 2 * workers + 4;
                for i in 0..stored {
                    let raw = noise(len + i, i as u64);
                    data.extend_from_slice(&raw);
                    let (scan, origin) = (classify_window(&raw, raw.len()), SegmentOrigin::of(&raw).unwrap());
                    let mut segment = bypass_segment(raw, &scan, origin, &opts);
                    segment.header.tier = if i == 0 { second } else { tier };
                    write_segment_record(&mut archive, &segment.header, &segment.payload).unwrap();
                }
                let trailer = EndTrailer {
                    total_orig_bytes: data.len() as u64,
                    segment_count: 1 + stored as u32,
                    global_crc32: crc32(&data),
                };
                write_end_trailer(&mut archive, &trailer).unwrap();
                (data, archive)
            };

            let tight = least_ceiling(workers, |mem| match tier {
                Tier::High => high_decode_schedule(first, payload, &hdr, mem, workers).map_or(1, |h| h.workers),
                Tier::Balanced => cb_decode_schedule(first, payload, &hdr, mem, workers).map_or(1, |c| c.workers),
                _ => (mem / decode_budget_for_segment(first, &hdr, mem).unwrap()).min(workers),
            });
            let mut ceilings = vec![(tight, workers + 1), (2048 * MIB, workers + 1 + room)];
            if tier == Tier::Turbo {
                // Full pools: a payload and two outputs for each worker.
                let needed = decode_budget_for_segment(first, &hdr, usize::MAX).unwrap();
                let buffers = (2 + 3 * workers) * (MIB + MIB / 64 + (128 << 10));
                ceilings.push((workers * needed + buffers + 4 * MIB, workers + 1));
            }
            let (data, archive) = archive_of(tier, 1000);
            for (max_mem, most) in ceilings {
                let filled = (0..20).any(|_| {
                    let (restored, in_flight) = decode_in_flight(&archive, max_mem, workers).unwrap();
                    assert!(restored == data, "{tier:?} L{level}");
                    let over = in_flight.iter().any(|&n| n > most);
                    assert!(!over, "{tier:?} L{level} under {max_mem} B, {most} at most: {in_flight:?}");
                    in_flight[0] == most
                });
                assert!(filled, "{tier:?} L{level} under {max_mem} B: never {most} in flight");
            }
            // The last byte of a segment that waits.
            let mut damaged = archive;
            let at = damaged.len() - (1 + END_TRAILER_LEN) - 1;
            damaged[at] ^= 1;
            let err = decode_in_flight(&damaged, 2048 * MIB, workers).unwrap_err();
            assert!(matches!(err, Error::CorruptStream(_)), "{tier:?} L{level}: {err:?}");

            let share = worker_budget_for_tier(Tier::UltraCm, level, hdr.max_mem_bytes as usize, MIB);
            for (second, len, max_mem) in [(tier, 2 * MIB, 2048 * MIB), (Tier::UltraCm, 1000, workers * share)] {
                let (data, archive) = archive_of(second, len);
                let (restored, in_flight) = decode_in_flight(&archive, max_mem, workers).unwrap();
                assert!(restored == data, "{tier:?} L{level}, then {second:?}");
                assert!(in_flight[0] <= 2, "{tier:?} L{level}, then {second:?}: {in_flight:?}");
            }
        }
    }

    /// Slow and fast segments in turn, a slow one first: with memory to spare or not, the archive
    /// is the one of a single thread at every thread count, and gives the data back in order.
    #[test]
    fn slow_and_fast_segments_keep_their_order() {
        let seg = 64 << 10;
        let mut data = Vec::new();
        for i in 0..36 {
            match i % 6 {
                0 => data.extend(words(seg, i)),
                4 => data.extend(vec![b'0'; seg]),
                _ => data.extend(noise(seg, i)),
            }
        }
        data.extend_from_slice(&sample_xml(900));
        for (tier, level) in enabled_levels() {
            for max_mem_bytes in [48 * MIB, 200 * MIB, 2048 * MIB] {
                let opts = |threads| ArchiveOptions {
                    tier,
                    level,
                    max_mem_bytes,
                    segment_bytes: seg,
                    threads,
                    ..ArchiveOptions::default()
                };
                let one = encode_bytes(&data, &opts(1)).0;
                for threads in [2, 4, 8, 22] {
                    let at = format!("{tier:?} L{level}, {} MiB, {threads} threads", max_mem_bytes / MIB);
                    assert!(encode_bytes(&data, &opts(threads)).0 == one, "{at}");
                    let mut restored = Vec::new();
                    decompress_stream(&mut &one[..], &mut restored, max_mem_bytes, threads).unwrap();
                    assert!(restored == data, "{at}");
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
            // Fill the ceiling with the current tree and block sizes. The room for
            // the pipeline leaves no memory for another helper at the full count.
            let house = |level, seg, slots| full_house_opts(level, seg * MIB, slots).0.max_mem_bytes / MIB;
            assert_eq!(beaten(9, 64, house(9, 64, 9), 16), (9, true));
            assert_eq!(beaten(6, 4, house(6, 4, 12), 16), (12, true));
            assert_eq!(beaten(9, 16, 2048, 16), (5, false), "five helpers have their memory");
            let four_helpers = (4 * turbo_helper_bytes(9, 64 * MIB).unwrap()).div_ceil(MIB) + 1;
            assert_eq!(beaten(9, 64, house(9, 64, 7) + four_helpers, 16), (7, false), "four of seven do");
            assert_eq!(beaten(9, 16, 1500, 16), (4, false), "three helpers for one of four workers");
            assert_eq!(beaten(6, 4, house(6, 4, 1), 16), (1, false), "the only worker");
            assert_eq!(beaten(6, 64, 5000, 16), (16, false), "no idle thread");
            assert_eq!(beaten(9, 1, 900, 16), (8, false), "a segment is one block");
        }
        if clamp_workers(4) == 4 {
            assert_eq!(beaten(9, 16, 5000, 4), (4, false), "no idle thread");
        }
        // Wherever it does, helpers get four times what one takes, after everything the pipeline holds.
        for (level, seg_mib) in (6..=9).flat_map(|level| [1, 4, 16, 64, 128].map(|seg| (level, seg))) {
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
        // Four blocks of level 6, enough for a helper.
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
        let (house, budget) = full_house_opts(6, seg, slots);
        assert_eq!(read(&house), slots - 1);
        if clamp_workers(0) >= slots + 3 {
            let idle_threads = ArchiveOptions { threads: 0, ..house.clone() };
            assert_eq!(read(&idle_threads), slots + 1, "a worker may make way for helpers");
        }
        // Elsewhere it reads only the four segments of the dictionary lookahead, which levels 4 and
        // 5 do without.
        let roomy = ArchiveOptions { max_mem_bytes: house.max_mem_bytes + budget, ..house.clone() };
        assert_eq!(read(&roomy), 4, "the threads set the number of workers");
        for level in [4, 5] {
            let (no_helper, budget) = full_house_opts(level, seg, slots);
            assert_eq!(no_helper.max_mem_bytes / budget, slots);
            assert_eq!(read(&no_helper), 0, "level {level} starts no helper and skips lookahead");
        }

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

    /// Transforms that keep the length are undone where the output lies. The bytes, and what is
    /// refused, are those of the decoder that takes any transform.
    #[cfg(feature = "cl")]
    #[test]
    fn a_transform_of_the_same_length_is_undone_in_the_output() {
        use uz_transforms::{dag::REPR_BCJ_X86, repr::REPR_BIJECT};
        // Samples of 16 bits, each close to the one before. The last byte is half a sample.
        let mut level = 0i32;
        let mut samples: Vec<u8> = pseudo_random(200_000, 3)
            .iter()
            .flat_map(|&b| {
                level += 4 * (i32::from(b) - 128) - level / 1024;
                (level as i16).to_le_bytes()
            })
            .collect();
        samples.push(9);
        // Code that calls a few functions from everywhere.
        let mut code = b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\x03\0\x3e\0".to_vec();
        for (i, b) in pseudo_random(60_000, 4).into_iter().enumerate() {
            code.extend_from_slice(&[0x48, 0x89, 0xC0 | (b & 7), 0xE8]);
            let target = u32::from(b >> 5) * 4096;
            code.extend_from_slice(&target.wrapping_sub(8 * i as u32).to_le_bytes());
        }
        let spare = SpareThreads::new(1);
        let budget = 512 * MIB;
        let mut scratch = StreamScratch::new();
        for (data, id) in [(&samples, REPR_BIJECT), (&code, REPR_BCJ_X86)] {
            for level in [3, 5, 6] {
                let options = ArchiveOptions { tier: Tier::Turbo, level, threads: 1, ..Default::default() };
                let mut archive = Vec::new();
                compress_stream(&mut &data[..], &mut archive, &options).unwrap();
                let (_, records) = extract_segment_records(&archive);
                let [(header, payload)] = &records[..] else { panic!("{} segments", records.len()) };
                assert_eq!(header.desc.repr_id, id, "level {level}");
                let mut out = vec![0xA5; data.len()];
                let direct = decode_same_length(header, payload, budget, &mut scratch, &mut out).unwrap();
                assert_eq!(direct, Some(header.orig_crc32), "level {level}");
                assert!(out == *data, "level {level}");

                let mut decode = |header: &SegmentHeader, payload: &[u8], out: &mut [u8]| {
                    decode_segment_to_slice(header.clone(), payload, budget, &spare, None, &mut scratch, out)
                };
                for at in (0..payload.len()).step_by(payload.len() / 40 + 1) {
                    let mut bad = payload.clone();
                    bad[at] ^= 0x10;
                    // A bit that means nothing may pass: the bytes are right then.
                    if decode(header, &bad, &mut out).is_ok() {
                        assert!(out == *data, "level {level}: byte {at} goes unseen");
                    }
                    assert!(decode(header, &payload[..at], &mut out).is_err(), "level {level}: cut at {at}");
                }
                let other_crc = SegmentHeader { orig_crc32: !header.orig_crc32, ..header.clone() };
                assert!(decode(&other_crc, payload, &mut out).is_err());
                let longer = SegmentHeader { transformed_len: header.transformed_len + 1, ..header.clone() };
                assert!(decode(&longer, payload, &mut out).is_err());
                let one_less = data.len() - 1;
                let shorter = SegmentHeader { orig_len: one_less as u32, ..header.clone() };
                assert!(decode(&shorter, payload, &mut out[..one_less]).is_err());
                decode(header, payload, &mut out).unwrap();
                assert!(out == *data, "level {level}: after errors");
            }
        }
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

    #[cfg(all(feature = "cc", feature = "multi-thread"))]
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

    #[cfg(all(feature = "cc", feature = "multi-thread"))]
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
                6,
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

    #[cfg(any(feature = "cl", feature = "cb"))]
    #[test]
    fn shared_dict_archive_roundtrips_through_every_reader_and_is_thread_invariant() {
        let data = shared_vocab_prose(2_400_000, 7);
        let cases: &[(Tier, i32)] = &[
            #[cfg(feature = "cl")]
            (Tier::Turbo, 6),
            #[cfg(feature = "cl")]
            (Tier::Turbo, 9),
            #[cfg(feature = "cb")]
            (Tier::Balanced, 9),
        ];
        for &(tier, level) in cases {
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

    /// Prose with a vocabulary disjoint from `shared_vocab_prose`, so a shared dictionary
    /// dominated by `shared_vocab_prose` is worse than this segment's own local dictionary.
    fn disjoint_vocab_prose(bytes: usize, mut seed: u32) -> Vec<u8> {
        const SYLLABLES: [&str; 16] = [
            "zx", "qv", "bk", "df", "gh", "jk", "mp", "wz", "cx", "vy", "bn", "fg", "hk", "jq",
            "kr", "pz",
        ];
        let mut vocab = Vec::with_capacity(400);
        for i in 0..400u32 {
            let mut w = String::new();
            let mut v = i.wrapping_mul(2_654_435_761) >> 5;
            for _ in 0..3 {
                w.push_str(SYLLABLES[(v % 16) as usize]);
                v /= 16;
            }
            vocab.push(w);
        }
        let mut out = Vec::with_capacity(bytes + 64);
        while out.len() < bytes {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let r = f64::from(seed >> 8) / f64::from(1u32 << 24);
            let idx = ((vocab.len() as f64).powf(r) as usize).saturating_sub(1);
            out.extend_from_slice(vocab[idx].as_bytes());
            out.extend_from_slice(if (seed >> 4).is_multiple_of(19) { b".\n" } else { b" " });
        }
        out
    }

    #[cfg(any(feature = "cl", feature = "cb"))]
    #[test]
    fn shared_dict_mixed_vocab_multi_segment_prefers_local_and_roundtrips() {
        let mut data = shared_vocab_prose(1_800_000, 7);
        data.extend_from_slice(&disjoint_vocab_prose(600_000, 13));
        data.extend_from_slice(&shared_vocab_prose(600_000, 19));
        data.extend_from_slice(&disjoint_vocab_prose(600_000, 29));

        let cases: &[(Tier, i32)] = &[
            #[cfg(feature = "cl")]
            (Tier::Turbo, 6),
            #[cfg(feature = "cl")]
            (Tier::Turbo, 9),
            #[cfg(feature = "cb")]
            (Tier::Balanced, 9),
        ];
        for &(tier, level) in cases {
            let (arc_1t, info_1t) = encode_bytes(&data, &shared_dict_opts(tier, level, 1));
            let (arc_4t, info_4t) = encode_bytes(&data, &shared_dict_opts(tier, level, 4));
            assert_eq!(arc_1t, arc_4t, "{tier:?} L{level} 1T vs 4T");
            assert_eq!(info_1t, info_4t, "{tier:?} L{level}");
            assert_ne!(info_1t.flags & ARCHIVE_FLAG_SHARED_DICT, 0, "{tier:?} L{level}");
            assert!(
                info_1t.segments.iter().any(|s| s.flags & SEG_FLAG_SHARED_WRT_DICT != 0),
                "{tier:?} L{level}: expected shared segments"
            );
            assert!(
                info_1t.segments.iter().any(|s| s.flags & SEG_FLAG_SHARED_WRT_DICT == 0),
                "{tier:?} L{level}: expected local-preferred segments"
            );
            let mut restored = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_1t), &mut restored, 256 * MIB, 4).unwrap();
            assert_eq!(restored, data, "{tier:?} L{level} roundtrip");
        }
    }

    /// The lookahead's dictionary is the one of the joined `pred_wrt` inputs of its segments,
    /// also when the cuts fall inside words.
    #[test]
    fn lookahead_dictionary_is_the_one_of_the_joined_segments() {
        let data = shared_vocab_prose(2_400_000, 7);
        let mut cases = Vec::new();
        if cfg!(feature = "cl") {
            cases.extend([(Tier::Turbo, 6), (Tier::Turbo, 9)]);
        }
        if cfg!(feature = "cb") {
            cases.extend([(Tier::Balanced, 1), (Tier::Balanced, 9)]);
        }
        for (tier, level) in cases {
            for ways in 2..=4usize {
                // Inside a word at every cut.
                let cut = |k: usize| match k * data.len() / ways {
                    0 => 0,
                    at if k == ways => at,
                    at => (at..).find(|&i| data[i - 1..=i].iter().all(u8::is_ascii_alphabetic)).unwrap(),
                };
                let parts: Vec<&[u8]> = (0..ways).map(|k| &data[cut(k)..cut(k + 1)]).collect();
                let opts = shared_dict_opts(tier, level, 4);
                let mut joined = Vec::new();
                let mut cfg = None;
                for p in &parts {
                    let scan = uz_transforms::scan_segment(p);
                    let Staged::Pw(pending) = apply_owned_staged(p.to_vec(), tier, scan.kind, 1, level) else {
                        panic!("{tier:?} L{level}: no pred_wrt layer");
                    };
                    assert!(pending.selects_pw());
                    joined.extend_from_slice(pending.pre());
                    cfg = Some(pending.config().clone());
                }
                let want = SharedPwDict::build(&joined, &cfg.unwrap()).unwrap();
                for slots in [1, 4] {
                    let whole = |p: &&[u8]| CutSegment { bytes: p.to_vec(), cut: p.len(), window: p.len(), by_content: false };
                    let raws = parts.iter().map(whole).collect();
                    let prepared = shared_dict_lookahead_prepare(
                        raws, &opts, 64 * MIB, slots, CorePreference::default(),
                    ).unwrap();
                    let (dict, _) = prepared.dict.expect("shared dictionary");
                    assert!(dict.as_bytes() == want.as_bytes(), "{tier:?} L{level}, {ways} parts, {slots} slots");
                }
            }
        }
    }

    /// Turbo L1 to L5 skip `pred_wrt` and code the first segment as soon as it is read.
    /// The other levels still look four segments ahead for a dictionary.
    #[test]
    fn turbo_fast_levels_skip_the_dictionary_lookahead() {
        for level in 1..=9 {
            let ahead = |tier| shared_dict_lookahead(&shared_dict_opts(tier, level, 4), 4 * MIB);
            assert_eq!(
                ahead(Tier::Turbo),
                if level <= 5 { 0 } else { 4 },
                "Turbo L{level}"
            );
            assert_eq!(ahead(Tier::Balanced), 4, "Balanced L{level}");
        }
    }

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc"))]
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
        for level in 1..=5 {
            no_dict(&text, &shared_dict_opts(Tier::Turbo, level, 4), "fast Turbo levels");
        }
        let binary = pseudo_random(2_400_000, 3);
        no_dict(&binary, &shared_dict_opts(Tier::Turbo, 6, 4), "binary");
        no_dict(&binary, &shared_dict_opts(Tier::Balanced, 9, 4), "binary balanced");
    }

    #[cfg(feature = "cl")]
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

    #[test]
    fn decode_pool_caps_respect_memory_budget() {
        let cap4m = (4 * MIB) + (4 * MIB) / 64 + (128 << 10);
        // 1T with ample memory gets full (1, 2); tight 1T shrinks gracefully.
        assert_eq!(decode_pool_caps(1, 64 * MIB, cap4m), (1, 2));
        assert_eq!(decode_pool_caps(1, 2 * cap4m + 1, cap4m), (0, 1));
        assert_eq!(decode_pool_caps(1, cap4m, cap4m), (0, 0));

        // 22 workers at --mem 256 with 4 MiB segments: pooled bytes stay within slack.
        let (p256, o256) = decode_pool_caps(22, 256 * MIB, cap4m);
        let in_flight_256 = (22 * 2 + 2) * cap4m + 22 * (2 * MIB);
        assert!(in_flight_256 + (p256 + o256) * cap4m <= 256 * MIB);

        // 22 workers at --mem 2048 with 4 MiB segments get full (22, 44).
        assert_eq!(decode_pool_caps(22, 2048 * MIB, cap4m), (22, 44));

        // 22 workers at --mem 2048 with 64 MiB segments get (0, 0) instead of exceeding budget.
        let cap64m = (64 * MIB) + (64 * MIB) / 64 + (128 << 10);
        assert_eq!(decode_pool_caps(22, 2048 * MIB, cap64m), (0, 0));

        // BufPool enforces max_len and max_cap.
        let mut pool = BufPool::new(1, 16);
        pool.push(Vec::with_capacity(32)); // exceeds max_cap
        assert!(pool.pop().is_none());
        pool.push(Vec::with_capacity(8));
        pool.push(Vec::with_capacity(8)); // exceeds max_len
        assert!(pool.pop().is_some());
        assert!(pool.pop().is_none());
    }

    /// 16-byte records where `biject_v2` selects a column-shuffling mode (`Shuf` / `ShufXor` /
    /// `ShufDelta`) that destroys cross-column matches: 256 random 16-byte templates emitted in
    /// back-to-back pairs `(t, t)`. Order-1 entropy within each column drops sharply (50% repeats),
    /// fooling `auto_select`, while plain order preserves full 32-byte matches across all columns.
    fn biject_hurt_records(nrec: usize) -> Vec<u8> {
        let mut s = 0x5EED_9401u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut templates = [[0u8; 16]; 256];
        for tpl in &mut templates {
            for b in tpl.iter_mut() {
                *b = (next() >> 24) as u8;
            }
        }
        let mut out = Vec::with_capacity(nrec * 16);
        for _ in 0..(nrec / 2) {
            let idx = (next() >> 16) as usize & 255;
            out.extend_from_slice(&templates[idx]);
            out.extend_from_slice(&templates[idx]);
        }
        out
    }

    /// Smooth 16-bit 2D image where `biject_v2` 2D prediction strongly reduces entropy and size.
    fn biject_help_image16(w: usize, h: usize) -> Vec<u8> {
        let mut s = 0x5EED_9402u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut out = Vec::with_capacity(w * h * 2);
        for y in 0..h {
            for x in 0..w {
                let noise = ((next() >> 24) % 5) as i32 - 2;
                let v = (1000 + (x as i32) * 3 + (y as i32) * 5 + noise) as u16;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn biject_plain_guard_reverts_when_transform_hurts_and_keeps_when_it_helps() {
        let hurt = biject_hurt_records(8_192); // 128 KiB
        let help = biject_help_image16(256, 256); // 128 KiB
        let hurt_scan = uz_transforms::scan_segment(&hurt);
        let help_scan = uz_transforms::scan_segment(&help);

        let tiers: &[(Tier, i32)] = &[
            #[cfg(feature = "cl")]
            (Tier::Turbo, 6),
            #[cfg(feature = "cb")]
            (Tier::Balanced, 1),
            #[cfg(feature = "cb")]
            (Tier::Balanced, 5),
            #[cfg(feature = "cb")]
            (Tier::Balanced, 6),
            #[cfg(feature = "cc")]
            (Tier::High, 1),
            #[cfg(feature = "cc")]
            (Tier::High, 5),
            #[cfg(feature = "cm")]
            (Tier::UltraCm, 1),
        ];

        for &(tier, level) in tiers {
            let opts = ArchiveOptions {
                tier,
                level,
                max_mem_bytes: 256 * MIB,
                segment_bytes: 256 << 10,
                threads: 1,
                write_index: true,
                bypass_high_entropy: false,
            };
            let budget = worker_budget_for_tier(tier, level, opts.max_mem_bytes, opts.segment_bytes);
            let spare = SpareThreads::new(0);

            // 1. Hurt case: biject_v2 auto-selects a record transform that inflates coded size;
            //    code_segment must revert to plain (`REPR_NONE`), stay `<= plain`, and round-trip.
            let (t_hurt, d_hurt) = apply_owned_mt_level(hurt.clone(), tier, hurt_scan.kind, 1, level);
            assert!(
                is_biject_record_or_image(&t_hurt, &d_hurt),
                "{tier:?} L{level}: expected non-BCJ REPR_BIJECT on hurt sample, got repr {}",
                d_hurt.repr_id
            );
            let origin_hurt = SegmentOrigin::of(&hurt).unwrap();
            let biject_only = code_segment_once(
                t_hurt.clone(),
                d_hurt.clone(),
                0,
                origin_hurt,
                &opts,
                budget,
                &spare,
                None,
                None,
                None,
                false,
            )
            .unwrap();
            let plain_desc = plain_descriptor(&hurt, hurt_scan.kind, is_cm_tier(tier));
            let plain_only = code_segment_once(
                hurt.clone(),
                plain_desc,
                0,
                origin_hurt,
                &opts,
                budget,
                &spare,
                None,
                None,
                None,
                false,
            )
            .unwrap();
            assert!(
                segment_wire_len(&plain_only).unwrap() < segment_wire_len(&biject_only).unwrap(),
                "{tier:?} L{level}: expected plain ({}) < biject ({}) on hurt sample",
                segment_wire_len(&plain_only).unwrap(),
                segment_wire_len(&biject_only).unwrap()
            );

            let (arc_hurt, _) = encode_bytes(&hurt, &opts);
            let (_, records_hurt) = extract_segment_records(&arc_hurt);
            assert_eq!(records_hurt.len(), 1);
            assert_eq!(
                records_hurt[0].0.desc.repr_id,
                uz_transforms::repr::REPR_NONE,
                "{tier:?} L{level}: guard should revert hurt sample to REPR_NONE"
            );
            assert!(
                records_hurt[0].0.stored_len <= plain_only.header.stored_len,
                "{tier:?} L{level}: stored_len should be <= plain"
            );
            let mut dec = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_hurt), &mut dec, opts.max_mem_bytes, 1).unwrap();
            assert!(dec == hurt, "{tier:?} L{level}: hurt sample decode mismatch");

            // 2. Help case: biject_v2 2D predictor genuinely helps; guard must keep REPR_BIJECT,
            //    stay strictly smaller than plain, and round-trip bit-exact.
            let (t_help, d_help) = apply_owned_mt_level(help.clone(), tier, help_scan.kind, 1, level);
            assert!(
                is_biject_record_or_image(&t_help, &d_help),
                "{tier:?} L{level}: expected non-BCJ REPR_BIJECT on help sample, got repr {}",
                d_help.repr_id
            );
            let origin_help = SegmentOrigin::of(&help).unwrap();
            let plain_help_desc = plain_descriptor(&help, help_scan.kind, is_cm_tier(tier));
            let plain_help = code_segment_once(
                help.clone(),
                plain_help_desc,
                0,
                origin_help,
                &opts,
                budget,
                &spare,
                None,
                None,
                None,
                false,
            )
            .unwrap();

            let (arc_help, _) = encode_bytes(&help, &opts);
            let (_, records_help) = extract_segment_records(&arc_help);
            assert_eq!(records_help.len(), 1);
            assert_eq!(
                records_help[0].0.desc.repr_id,
                uz_transforms::repr::REPR_BIJECT,
                "{tier:?} L{level}: guard should keep REPR_BIJECT when it helps"
            );
            assert!(
                records_help[0].0.stored_len < plain_help.header.stored_len,
                "{tier:?} L{level}: biject ({}) should beat plain ({}) on smooth 16-bit image",
                records_help[0].0.stored_len,
                plain_help.header.stored_len
            );
            let mut dec = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_help), &mut dec, opts.max_mem_bytes, 1).unwrap();
            assert!(dec == help, "{tier:?} L{level}: help sample decode mismatch");
        }
    }

    /// The levels that take a clear gain for granted. The slow ones make sure, and Turbo L1 and L2
    /// have no such samples.
    #[test]
    fn only_fast_levels_code_a_clear_prediction_once() {
        for (tier, levels, share) in [
            (Tier::Turbo, 3..=5, 18),
            (Tier::Balanced, 1..=5, 13),
            (Tier::High, 1..=3, 13),
            // None.
            (Tier::UltraCm, 10..=10, 0),
        ] {
            for level in 1..=9 {
                let want = levels.contains(&level).then_some(share);
                assert_eq!(clear_prediction(tier, level), want, "{tier:?} L{level}");
            }
        }
    }

    /// 4 MiB segment where Turbo L2/L3 `fast_planes` selects a harmful `REPR_BIJECT` (`Shuf` or
    /// `ShufDelta`) whose coded payload (~2+ MiB) exceeds the ~256 KiB..1.15 MiB headroom of
    /// `worker_budget`, while plain L2/L3 compresses much smaller (~1.3..1.5 MiB).
    #[cfg(feature = "cl")]
    fn turbo_fast_biject_hurt_4m() -> Vec<u8> {
        const LEN: usize = 4 * MIB;
        const WINDOW: usize = 128 << 10;
        let mut s = 0x5EED_1051u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        // Body: 512 random 16-byte templates emitted in runs so plain LZ matches whole records,
        // while stride-2/4 plane splitting breaks matches and keeps payload ~2+ MiB.
        let mut templates = [[0u8; 16]; 512];
        for tpl in &mut templates {
            for b in tpl.iter_mut() {
                *b = (next() >> 24) as u8;
            }
        }
        let mut out = Vec::with_capacity(LEN);
        while out.len() < LEN {
            let idx = (next() >> 16) as usize & 511;
            let mut rec = templates[idx];
            // Light per-instance perturbation in 2 bytes keeps plain ~1.4 MiB and biject ~2.2 MiB.
            rec[3] ^= (next() >> 24) as u8 & 0x0f;
            rec[11] ^= (next() >> 24) as u8 & 0x0f;
            out.extend_from_slice(&rec);
            out.extend_from_slice(&templates[idx]);
        }
        out.truncate(LEN);

        // Stamp smooth 4-byte-stride numeric runs over the `byte_stride` (1/8) and `fast_planes`
        // (1/4 and 3/4) probe windows so Turbo L2/L3 selects a stride-4 `REPR_BIJECT` transform.
        let fill_smooth4 = |slice: &mut [u8], seed: u64| {
            let mut rng = seed;
            let mut acc: u16 = 0x2000;
            for chunk in slice.as_chunks_mut::<4>().0 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let step = (((rng >> 32) & 3) as i16) - 1;
                acc = acc.wrapping_add_signed(step);
                let [lo, hi] = acc.to_le_bytes();
                chunk[0] = lo;
                chunk[1] = hi;
                chunk[2] = lo.wrapping_add(0x40);
                chunk[3] = hi ^ 0x55;
            }
        };
        let stride_start = LEN / 8;
        fill_smooth4(&mut out[stride_start..stride_start + (16 << 10)], 0x105A);
        for quarter in [1usize, 3] {
            let start = (LEN - WINDOW) / 4 * quarter / 4 * 4;
            fill_smooth4(&mut out[start..start + WINDOW], 0x105B + quarter as u64);
        }
        out
    }

    /// 4 MiB segment where Turbo L2/L3 `fast_planes` selects a genuinely helpful `REPR_BIJECT`
    /// whose coded payload is > 1.5 MiB (exercising both roomy and tight spilled re-encode paths).
    #[cfg(feature = "cl")]
    fn turbo_fast_biject_help_4m() -> Vec<u8> {
        const LEN: usize = 4 * MIB;
        let mut out = Vec::with_capacity(LEN);
        let mut rng = 0x5EED_1052u64;
        let mut acc: u16 = 0x4000;
        for _ in 0..(LEN / 4) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let delta = (((rng >> 32) % 17) as i16) - 8;
            acc = acc.wrapping_add_signed(delta);
            let [lo, hi] = acc.to_le_bytes();
            let b2 = ((rng >> 16) as u8) & 0x3f;
            let b3 = (rng >> 8) as u8;
            out.extend_from_slice(&[lo, hi, b2, b3]);
        }
        out
    }

    /// Regression: at Turbo L2/L3, subtracting `biject_seg.payload.len()` from
    /// `worker_budget` dropped `plain_budget` below L1's minimum, forcing `plain` to raw store and
    /// allowing harmful `biject_v2` transforms to win. Verify both roomy (`-m256`) and tight
    /// (`-m16`, spilled path) budgets code `plain` at the full requested level, revert harmful
    /// transforms, keep helpful ones, and remain bit-identical across `--mem` and thread counts.
    #[cfg(feature = "cl")]
    #[test]
    fn turbo_l2_l3_plain_budget_does_not_force_raw_store() {
        let hurt = turbo_fast_biject_hurt_4m();
        let help = turbo_fast_biject_help_4m();
        let hurt_scan = uz_transforms::scan_segment(&hurt);
        let help_scan = uz_transforms::scan_segment(&help);

        for level in [2, 3] {
            let budget = worker_budget_for_tier(Tier::Turbo, level, 256 * MIB, 4 * MIB);
            let spare = SpareThreads::new(0);
            let base_opts = ArchiveOptions {
                tier: Tier::Turbo,
                level,
                max_mem_bytes: 256 * MIB,
                segment_bytes: 4 * MIB,
                threads: 1,
                write_index: true,
                bypass_high_entropy: true,
            };

            // 1. Hurt case: verify `biject` runs and its payload would have exceeded L2/L3 slack.
            let (t_hurt, d_hurt) = apply_owned_mt_level(hurt.clone(), Tier::Turbo, hurt_scan.kind, 1, level);
            assert!(
                is_biject_record_or_image(&t_hurt, &d_hurt),
                "Turbo L{level}: expected non-BCJ REPR_BIJECT on hurt 4 MiB fixture"
            );
            let origin_hurt = SegmentOrigin::of(&hurt).unwrap();
            let biject_only = code_segment_once(
                t_hurt,
                d_hurt,
                0,
                origin_hurt,
                &base_opts,
                budget,
                &spare,
                None,
                None,
                None,
                false,
            )
            .unwrap();
            // Confirm the old `worker_budget - biject.payload.len()` would fail to code plain at L1..level.
            let squeezed = budget.saturating_sub(biject_only.payload.len());
            let squeezed_plan = MemoryPlan::compute(squeezed, hurt.len(), hurt_scan.kind, Tier::Turbo);
            let squeezed_plain = encode_tier_payload(
                &hurt,
                &plain_descriptor(&hurt, hurt_scan.kind, false),
                &squeezed_plan,
                level,
                &spare,
            );
            assert!(
                squeezed_plain.is_err() || squeezed_plain.as_ref().is_ok_and(|p| p[1] == 0),
                "Turbo L{level}: fixture must trigger raw-store fallback under old plain_budget={squeezed}"
            );

            // Both roomy (-m256, keep path) and tight (-m16, spilled path) must revert to coded plain at `level`.
            let mut prev_payload: Option<Vec<u8>> = None;
            for (mem, threads) in [(256 * MIB, 1), (256 * MIB, 4), (16 * MIB, 1), (64 * MIB, 4)] {
                let opts = ArchiveOptions { max_mem_bytes: mem, threads, ..base_opts };
                let (arc, _) = encode_bytes(&hurt, &opts);
                let (_, records) = extract_segment_records(&arc);
                assert_eq!(records.len(), 1, "Turbo L{level} mem={mem} j={threads}");
                let (hdr, payload) = &records[0];
                assert_eq!(hdr.desc.repr_id, uz_transforms::repr::REPR_NONE, "Turbo L{level} mem={mem}");
                assert_eq!(hdr.flags & SEG_FLAG_BYPASS_STORE, 0, "Turbo L{level} mem={mem}: bypassed");
                assert_eq!(payload[1], level as u8, "Turbo L{level} mem={mem}: downgraded cl level");
                assert!(
                    (hdr.stored_len as usize) < biject_only.payload.len(),
                    "Turbo L{level} mem={mem}: plain ({}) should beat biject ({})",
                    hdr.stored_len,
                    biject_only.payload.len()
                );
                if let Some(prev) = &prev_payload {
                    assert!(payload == prev, "Turbo L{level} mem={mem} j={threads}: payload diverged");
                } else {
                    prev_payload = Some(payload.clone());
                }
                let mut dec = Vec::new();
                decompress_stream(&mut Cursor::new(&arc), &mut dec, mem, 1).unwrap();
                assert!(dec == hurt, "Turbo L{level} mem={mem}: hurt decode mismatch");
            }

            // 2. Help case: biject genuinely wins; roomy (-m256) and tight spilled (-m16) must both
            //    keep REPR_BIJECT with identical payloads and exact round-trip.
            let (t_help, d_help) = apply_owned_mt_level(help.clone(), Tier::Turbo, help_scan.kind, 1, level);
            assert!(
                is_biject_record_or_image(&t_help, &d_help),
                "Turbo L{level}: expected non-BCJ REPR_BIJECT on help 4 MiB fixture"
            );
            let origin_help = SegmentOrigin::of(&help).unwrap();
            let plain_help = code_segment_once(
                help.clone(),
                plain_descriptor(&help, help_scan.kind, false),
                0,
                origin_help,
                &base_opts,
                budget,
                &spare,
                None,
                None,
                None,
                false,
            )
            .unwrap();
            let mut prev_help_payload: Option<Vec<u8>> = None;
            for (mem, threads) in [(256 * MIB, 1), (16 * MIB, 1), (64 * MIB, 4)] {
                let opts = ArchiveOptions { max_mem_bytes: mem, threads, ..base_opts };
                let (arc, _) = encode_bytes(&help, &opts);
                let (_, records) = extract_segment_records(&arc);
                assert_eq!(records.len(), 1, "Turbo L{level} help mem={mem}");
                let (hdr, payload) = &records[0];
                assert_eq!(hdr.desc.repr_id, uz_transforms::repr::REPR_BIJECT, "Turbo L{level} help mem={mem}");
                assert_eq!(payload[1], level as u8, "Turbo L{level} help mem={mem}: downgraded cl level");
                assert!(
                    (hdr.stored_len as usize) < plain_help.payload.len(),
                    "Turbo L{level} help mem={mem}: biject ({}) should beat plain ({})",
                    hdr.stored_len,
                    plain_help.payload.len()
                );
                if let Some(prev) = &prev_help_payload {
                    assert!(payload == prev, "Turbo L{level} help mem={mem} j={threads}: spilled re-encode diverged");
                } else {
                    prev_help_payload = Some(payload.clone());
                }
                let mut dec = Vec::new();
                decompress_stream(&mut Cursor::new(&arc), &mut dec, mem, 1).unwrap();
                assert!(dec == help, "Turbo L{level} help mem={mem}: decode mismatch");
            }
        }
    }

    #[cfg(feature = "cb")]
    #[test]
    fn balanced_tight_mem_clamps_window_instead_of_raw_storing() {
        let make_opts = |level: i32, max_mem: usize, seg: usize, threads: usize| ArchiveOptions {
            tier: Tier::Balanced,
            level,
            max_mem_bytes: max_mem,
            segment_bytes: seg,
            threads,
            write_index: true,
            bypass_high_entropy: true,
        };

        // 1. Roomy/default `--mem` options must stay completely untouched (zero archive change).
        for (level, max_mem, seg) in [
            (5, 2048 * MIB, 4 * MIB),
            (5, 256 * MIB, 4 * MIB),
            (9, 2048 * MIB, 24 * MIB),
            (9, 900 * MIB, 24 * MIB),
            (9, 576 * MIB, 16 * MIB),
            (9, 256 * MIB, 4 * MIB),
        ] {
            let opts = make_opts(level, max_mem, seg, 1);
            let plan = segment_window_plan(&opts);
            assert_eq!(plan.seg_window, seg, "roomy L{level} -m{} -s{}", max_mem / MIB, seg / MIB);
            assert!(!plan.clamped, "roomy L{level} -m{} -s{} should not clamp", max_mem / MIB, seg / MIB);
            assert!(plan.effective_level >= 1);
        }

        // 2. Tight `--mem` with explicit `-s64`/`-s256` clamps cleanly to a window
        //    that satisfies BOTH encode and decode fits at the highest viable level.
        for (level, max_mem, req_seg, expected_level, min_win, max_win) in [
            (9, 2048 * MIB, 256 * MIB, 9, 120 * MIB, 126 * MIB),
            (9, 256 * MIB, 64 * MIB, 9, 14 * MIB, 15 * MIB),
            (9, 256 * MIB, 256 * MIB, 9, 14 * MIB, 15 * MIB),
            (5, 256 * MIB, 64 * MIB, 5, 15 * MIB, 16 * MIB),
            (5, 256 * MIB, 256 * MIB, 5, 15 * MIB, 16 * MIB),
            // Mid-tight ceiling where `18 * w < 128 MiB` forces fixed-point convergence to the
            // 64 MiB floor so both encode and legacy decode fit L9 cleanly.
            (9, 128 * MIB, 64 * MIB, 9, 2 * MIB, 3 * MIB),
            // Extreme tight ceilings where L8-L9 24 MiB tables don't fit: steps down to L7.
            (9, 32 * MIB, 64 * MIB, 7, MIB, 2 * MIB),
            (9, 32 * MIB, 4 * MIB, 7, MIB, 2 * MIB),
            (5, 32 * MIB, 4 * MIB, 5, MIB, 2 * MIB),
            (9, 8 * MIB, 64 * MIB, 7, 200 << 10, 260 << 10),
        ] {
            let opts = make_opts(level, max_mem, req_seg, 1);
            let plan = segment_window_plan(&opts);
            assert!(plan.clamped, "L{level} -m{} -s{} must clamp", max_mem / MIB, req_seg / MIB);
            assert_eq!(
                plan.effective_level, expected_level,
                "L{level} -m{} -s{}: unexpected effective_level",
                max_mem / MIB,
                req_seg / MIB
            );
            assert!(
                plan.seg_window >= min_win && plan.seg_window <= max_win,
                "L{level} -m{} -s{}: seg_window={} not in [{min_win}, {max_win}]",
                max_mem / MIB,
                req_seg / MIB,
                plan.seg_window
            );
            // Verify the chosen window passes BOTH encode and decode fits with transform headroom.
            let len = clamped_transformed_len(plan.seg_window);
            let enc_plan = MemoryPlan::compute(plan.worker_budget, len, StreamKind::Generic, Tier::Balanced);
            assert!(uz_models::traits::tier_encode_fits(&enc_plan, len, plan.effective_level));
            let dec_budget = decode_budget_for_window(Tier::Balanced, level, max_mem, plan.seg_window, len);
            let dec_plan = MemoryPlan::compute(dec_budget, len, StreamKind::Generic, Tier::Balanced);
            assert!(uz_models::traits::tier_decode_fits(&dec_plan, len, plan.effective_level));
        }

        // Sub-floor ceiling (`-m4` < 4 MiB BWT tables): reports effective_level == 0 cleanly.
        let sub_floor = segment_window_plan(&make_opts(9, 4 * MIB, 64 * MIB, 1));
        assert_eq!(sub_floor.effective_level, 0);

        // 3. End-to-end streaming compression & same-`--mem` decompression on multi-segment inputs
        //    for `-b5 -s64 -m256`, `-b9 -s64 -m256`, and extreme `-b9 -s64 -m32` + `1T == 4T` parity.
        let mut data = Vec::with_capacity(20 * MIB);
        for i in 0u32.. {
            data.extend_from_slice(
                format!(
                    "Record {i:06}: UltraZip tight memory clamping regression line with repeated English prose and structured tokens [{}].\n",
                    i % 97
                )
                .as_bytes(),
            );
            if data.len() >= 18 * MIB {
                break;
            }
        }
        for (level, max_mem, req_seg, expected_profile) in [
            (5, 256 * MIB, 64 * MIB, 5u8),
            (9, 256 * MIB, 64 * MIB, 9u8),
            (9, 128 * MIB, 64 * MIB, 9u8),
            (9, 32 * MIB, 64 * MIB, 7u8),
        ] {
            let input = if max_mem <= 32 * MIB { &data[..4 * MIB] } else { &data[..] };
            let opts_1t = make_opts(level, max_mem, req_seg, 1);
            let opts_4t = make_opts(level, max_mem, req_seg, 4);
            let mut arc_1t = Vec::new();
            let info_1t = compress_stream(&mut Cursor::new(input), &mut arc_1t, &opts_1t).unwrap();
            let mut arc_4t = Vec::new();
            let info_4t = compress_stream(&mut Cursor::new(input), &mut arc_4t, &opts_4t).unwrap();

            assert!(arc_1t == arc_4t, "Balanced L{level} -m{}: 1T != 4T", max_mem / MIB);
            assert_eq!(info_1t, info_4t);
            assert!(
                info_1t.segments.len() >= 2,
                "Balanced L{level} -m{}: expected multi-segment clamping, got {} segs",
                max_mem / MIB,
                info_1t.segments.len()
            );
            assert!(
                arc_1t.len() < input.len() / 5,
                "Balanced L{level} -m{}: fell back to raw store ({} / {} B)",
                max_mem / MIB,
                arc_1t.len(),
                input.len()
            );
            let (_, records) = extract_segment_records(&arc_1t);
            for (seg_hdr, payload) in &records {
                assert_eq!(seg_hdr.flags & SEG_FLAG_BYPASS_STORE, 0);
                assert_eq!(payload[0], Tier::Balanced as u8);
                assert_eq!(
                    payload[1], expected_profile,
                    "Balanced L{level} -m{}: expected coded profile L{expected_profile}, got L{}",
                    max_mem / MIB,
                    payload[1]
                );
            }
            for threads in [1usize, 4] {
                let mut dec = Vec::new();
                decompress_stream(&mut Cursor::new(&arc_1t), &mut dec, max_mem, threads).unwrap();
                assert!(dec == input, "Balanced L{level} -m{} {threads}T decode mismatch", max_mem / MIB);
            }
        }
    }

    #[cfg(all(feature = "cl", feature = "cc", feature = "cm"))]
    #[test]
    fn high_turbo_and_ultracm_clamp_explicit_oversized_segments_under_tight_mem() {
        let mut data = Vec::with_capacity(4 * MIB);
        for i in 0u32.. {
            data.extend_from_slice(
                format!("Line {i:05}: compressible multi-tier clamping verification payload {}.\n", i % 53)
                    .as_bytes(),
            );
            if data.len() >= 4 * MIB {
                break;
            }
        }

        // High: `-h5 -s128 -m256`, `-h9 -s256 -m512`, and tiny `-h1 -s4 -m8`, which has no room for the
        // model of level 3.
        for (level, max_mem, req_seg, expected_level) in [
            (5, 256 * MIB, 128 * MIB, 5),
            (9, 512 * MIB, 256 * MIB, 9),
            (1, 8 * MIB, 4 * MIB, 2),
        ] {
            let opts = ArchiveOptions {
                tier: Tier::High,
                level,
                max_mem_bytes: max_mem,
                segment_bytes: req_seg,
                threads: 1,
                write_index: true,
                bypass_high_entropy: true,
            };
            let plan = segment_window_plan(&opts);
            assert!(plan.clamped, "High L{level} -m{} -s{} should clamp", max_mem / MIB, req_seg / MIB);
            assert_eq!(plan.effective_level, expected_level);
        }
        // End-to-end High `-h1 -s4 -m8` on 4 MiB: compresses into multiple segments instead of raw-storing.
        let high_opts = ArchiveOptions {
            tier: Tier::High,
            level: 1,
            max_mem_bytes: 8 * MIB,
            segment_bytes: 4 * MIB,
            threads: 2,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut high_arc = Vec::new();
        let high_info = compress_stream(&mut Cursor::new(&data), &mut high_arc, &high_opts).unwrap();
        assert!(high_info.segments.len() >= 2);
        assert!(high_arc.len() < data.len() / 5, "High L1 -m8 raw-stored: {}", high_arc.len());
        let mut high_dec = Vec::new();
        decompress_stream(&mut Cursor::new(&high_arc), &mut high_dec, 8 * MIB, 2).unwrap();
        assert!(high_dec == data);

        // Turbo: `-t1 -s4 -m8` and `-t5 -s16 -m16` clamp instead of silently raw-storing.
        for (level, max_mem, req_seg) in [(1, 8 * MIB, 4 * MIB), (5, 16 * MIB, 16 * MIB)] {
            let opts_1t = ArchiveOptions {
                tier: Tier::Turbo,
                level,
                max_mem_bytes: max_mem,
                segment_bytes: req_seg,
                threads: 1,
                write_index: true,
                bypass_high_entropy: true,
            };
            let plan = segment_window_plan(&opts_1t);
            assert!(plan.clamped, "Turbo L{level} -m{} -s{} should clamp", max_mem / MIB, req_seg / MIB);
            assert!(plan.effective_level >= 1);
            let mut arc_1t = Vec::new();
            let info = compress_stream(&mut Cursor::new(&data), &mut arc_1t, &opts_1t).unwrap();
            assert!(info.segments.len() >= 2);
            assert!(arc_1t.len() < data.len() / 4, "Turbo L{level} -m{} raw-stored: {}", max_mem / MIB, arc_1t.len());
            let mut arc_4t = Vec::new();
            compress_stream(&mut Cursor::new(&data), &mut arc_4t, &ArchiveOptions { threads: 4, ..opts_1t }).unwrap();
            assert!(arc_1t == arc_4t, "Turbo L{level} -m{}: 1T != 4T", max_mem / MIB);
            let mut dec = Vec::new();
            decompress_stream(&mut Cursor::new(&arc_1t), &mut dec, max_mem, 2).unwrap();
            assert!(dec == data);
        }

        // UltraCm: `-u5 -s32 -m32` clamps instead of silently raw-storing (`reserve = 30 MiB`
        // leaves only 2 MiB for CoreCM tables at the un-clamped 15 MiB window).
        let cm_opts = ArchiveOptions {
            tier: Tier::UltraCm,
            level: 5,
            max_mem_bytes: 32 * MIB,
            segment_bytes: 32 * MIB,
            threads: 1,
            write_index: true,
            bypass_high_entropy: true,
        };
        let cm_plan = segment_window_plan(&cm_opts);
        assert!(cm_plan.clamped, "UltraCm L5 -m32 -s32 should clamp");
        assert!(cm_plan.effective_level >= 1, "UltraCm L5 -m32 -s32 should fit after clamping");
        // Sub-floor `-m4` is below CoreCM's fixed table floor and reports level 0.
        assert_eq!(
            segment_window_plan(&ArchiveOptions { max_mem_bytes: 4 * MIB, ..cm_opts }).effective_level,
            0
        );
        // Verify UltraCm encodes & decodes cleanly under `-m32` (use a small 256 KiB slice for speed).
        let cm_slice = &data[..256 << 10];
        let mut cm_arc = Vec::new();
        compress_stream(&mut Cursor::new(cm_slice), &mut cm_arc, &cm_opts).unwrap();
        assert!(cm_arc.len() < cm_slice.len() / 4, "UltraCm L5 -m32 raw-stored: {}", cm_arc.len());
        let mut cm_dec = Vec::new();
        decompress_stream(&mut Cursor::new(&cm_arc), &mut cm_dec, 32 * MIB, 1).unwrap();
        assert!(cm_dec == cm_slice);
    }
}
