// Self-contained BWT speed codec ("UB" v3 container) for ultra-zip.

pub mod bwt_cm;
pub mod fast_wrt;
pub mod lzp;
pub mod qlfc;
pub mod sais;

#[cfg(any(test, feature = "debug-trace"))]
mod cpu_time;
mod stage_clock;

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use uz_kernels::{Error, Result, SpareThreads};
use uz_transforms::repr;
use uz_kernels::crc32::{crc32, crc32_update};
use bwt_cm::{
    bwt_cm_fast_decode, bwt_cm_fast_encode, bwt_cm_ultra_decode, bwt_cm_ultra_encode,
};
use fast_wrt::{fast_wrt_decode, fast_wrt_encode, fast_wrt_encode_with_groups};
use lzp::{e8e9_detect, e8e9_forward, e8e9_inverse, lzp_decode, lzp_encode, lzp_encode_segment};
use qlfc::{qlfc_decode, qlfc_encode};
#[cfg(test)]
use sais::bwt_forward;
use sais::{bwt_forward_with_threads, bwt_inverse_with_threads, BwtResult};

use crate::traits::spare_beside_caller;

const UB_VERSION: u8 = 3;
const UB_HEADER_SIZE: usize = 24;
const MAX_CONCURRENT_BWT: usize = 2;
const STREAM_IO_BUF: usize = 1 << 20;

#[cold]
fn io_err(ctx: impl std::fmt::Display, e: std::io::Error) -> Error {
    Error::Io(std::io::Error::new(e.kind(), format!("{ctx}: {e}")))
}

#[cold]
fn eof_or_io(eof_msg: &'static str, e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::CorruptStream(eof_msg.into())
    } else {
        io_err(eof_msg, e)
    }
}

/// Locks `m`, recovering the guard if a worker panicked while holding it.
///
/// The guarded state is plain counters and work queues that are never left
/// half-updated across a panic point, and `std::thread::scope` re-raises any
/// worker panic (`crate::EndOnPanic` lets it end), so recovering cannot turn a
/// crash into a silently bad result.
#[inline]
fn lock_mutex<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Condvar::wait` with the same poison recovery as [`lock_mutex`].
#[inline]
fn wait_cv<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(g).unwrap_or_else(PoisonError::into_inner)
}

// Lightweight semaphore bounding peak concurrent BWT forward/inverse memory
// while letting all T worker threads run entropy coding (bwt_cm / qlfc) in parallel.
struct BwtLimiter {
    avail: Mutex<usize>,
    cv: Condvar,
}

struct BwtPermit<'a>(&'a BwtLimiter);

impl BwtLimiter {
    fn new(max_concurrent: usize) -> Self {
        Self {
            avail: Mutex::new(max_concurrent.max(1)),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self) -> BwtPermit<'_> {
        let mut avail = lock_mutex(&self.avail);
        while *avail == 0 {
            avail = wait_cv(&self.cv, avail);
        }
        *avail -= 1;
        BwtPermit(self)
    }
}

impl Drop for BwtPermit<'_> {
    fn drop(&mut self) {
        let mut avail = lock_mutex(&self.0.avail);
        *avail += 1;
        self.0.cv.notify_one();
    }
}

#[inline]
fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

#[inline]
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

#[inline]
fn get_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline]
fn get_u64(p: &[u8]) -> u64 {
    u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]])
}

#[inline]
fn level_block_size(level: i32) -> u32 {
    // Levels 4 (QLFC) and 5 (fast BWT-CM) intentionally share 16 MiB, matching
    // `level_block_size` in the C++ reference (src/bwt/bwt_codec.h).
    match level {
        ..=1 => 2 << 20,
        2 => 4 << 20,
        3 => 8 << 20,
        4 | 5 => 16 << 20,
        6 => 32 << 20,
        _ => 100 << 20,
    }
}

fn compress_block(p: &[u8], level: i32, bwt_lim: Option<&BwtLimiter>) -> Vec<u8> {
    let _clock = stage_clock::start("cb_encode");
    stage_clock::num("n", || p.len());
    compress_block_impl(p, level, bwt_lim, true, None)
}

/// `bands` holds the threads the block may take for its BWT and entropy bands (bounded segments only).
fn compress_block_impl(
    p: &[u8],
    level: i32,
    bwt_lim: Option<&BwtLimiter>,
    preprocess: bool,
    bands: Option<&SpareThreads>,
) -> Vec<u8> {
    let n = p.len();
    if n == 0 {
        return Vec::new();
    }

    // Step 1: optional pre-filter (1 = x86 E8/E9, 2 = Fast-WRT text transform)
    let mut filter_id = 0u8;
    let mut work: Vec<u8> = Vec::new();
    if preprocess && level >= 2 && e8e9_detect(p) {
        work.extend_from_slice(p);
        e8e9_forward(&mut work);
        filter_id = 1;
    } else if preprocess && level >= 2 {
        let wrt_opt = if level >= 6 {
            fast_wrt_encode_with_groups(p, 3, 1024, 32)
        } else if level >= 4 {
            fast_wrt_encode_with_groups(p, 3, 256, 32)
        } else {
            fast_wrt_encode(p, 2)
        };
        if let Some(wrt) = wrt_opt {
            work = wrt;
            filter_id = 2;
        }
    }
    let cur_n = if filter_id != 0 { work.len() } else { n };
    if preprocess {
        stage_clock::lap("filter");
    }

    // Step 2: optional LZP pre-pass
    let lzp_hbits = if level <= 3 {
        16
    } else if level <= 5 {
        18
    } else if level <= 7 {
        19
    } else {
        20
    };
    let lzp_minlen = if level >= 8 { 32u8 } else { 128u8 };
    if preprocess && level >= 2 {
        let src = if filter_id != 0 { &work[..] } else { p };
        let lzp = lzp_encode(src, lzp_hbits, lzp_minlen);
        stage_clock::lap("lzp");
        if let Some((buf, esc)) = lzp {
            drop(work);
            let lzp = LzpHeader { esc, hash_bits: lzp_hbits, min_len: lzp_minlen };
            return code_block(p, Some(buf), filter_id, cur_n, Some(lzp), level, bwt_lim, bands);
        }
    }
    let src = if filter_id != 0 { Some(work) } else { None };
    code_block(p, src, filter_id, cur_n, None, level, bwt_lim, bands)
}

/// LZP parameters recorded in a block header.
#[derive(Clone, Copy)]
struct LzpHeader {
    esc: u8,
    hash_bits: i32,
    min_len: u8,
}

/// Bit 6 of the block flags: the entropy stage is cut into independent bands. Only bounded
/// segments of levels 8-9 write it; UB streams reject it.
const BLOCK_FLAG_BANDS: u8 = 0x40;
/// Most entropy bands in one block.
const MAX_BANDS: usize = 4;
/// BWT output per band, at least on average: a block of `bwt_n` bytes has at most
/// `bwt_n / MIN_BAND_BYTES` bands, which bounds the coder states they hold.
const MIN_BAND_BYTES: usize = 1 << 20;

/// Bands the encoder cuts a `bwt_n`-byte BWT output into. It depends on the length only,
/// never on the thread count, so archives are identical at every thread count.
fn band_count(bwt_n: usize) -> usize {
    (bwt_n / MIN_BAND_BYTES).clamp(1, MAX_BANDS)
}

/// End of band `i` of `k` over `n` bytes as the encoder cuts them.
fn band_end(n: usize, k: usize, i: usize) -> usize {
    ((i as u64 + 1) * n as u64 / k as u64) as usize
}

/// Runs `f(i)` for every `i < k` on up to `threads` threads; the results keep index order.
fn run_bands<T: Send>(k: usize, spare: &SpareThreads, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let claim = || Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < k);
    let slots: Vec<Mutex<Option<T>>> = (0..k).map(|_| Mutex::new(None)).collect();
    let run = |i: usize| {
        let r = f(i);
        *lock_mutex(&slots[i]) = Some(r);
    };
    let (claim, run) = (&claim, &run);
    let clock = &stage_clock::workers();
    let mut helpers_spawned = 0usize;
    std::thread::scope(|s| {
        while let Some(mine) = claim() {
            // Asked again before each band: a segment worker may have become free meanwhile.
            while next.load(Ordering::Relaxed) < k && helpers_spawned < spare.fair_helper_cap() {
                let Some(slot) = spare.try_take() else { break };
                let Some(first) = claim() else { break };
                helpers_spawned += 1;
                s.spawn(move || {
                    let _slot = slot;
                    let mut band = Some(first);
                    while let Some(i) = band {
                        run(i);
                        band = claim();
                    }
                    clock.thread_done();
                });
            }
            run(mine);
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner).expect("every band ran"))
        .collect()
}

/// Codes `l` as `k` bands with independent ultra CM states and appends the band table (`k`,
/// then the raw and coded length of each band) and the streams to `coded`.
fn encode_bands(l: &[u8], k: usize, spare: &SpareThreads, coded: &mut Vec<u8>) {
    let n = l.len();
    let start = |i: usize| if i == 0 { 0 } else { band_end(n, k, i - 1) };
    let streams = run_bands(k, spare, |i| {
        let band = &l[start(i)..band_end(n, k, i)];
        let mut s = Vec::with_capacity(band.len() / 3 + 64);
        bwt_cm_ultra_encode(band, &mut s);
        s
    });
    coded.reserve_exact(1 + 8 * k + streams.iter().map(Vec::len).sum::<usize>());
    coded.push(k as u8);
    for (i, s) in streams.iter().enumerate() {
        put_u32(coded, (band_end(n, k, i) - start(i)) as u32);
        put_u32(coded, s.len() as u32);
    }
    for s in streams {
        coded.extend_from_slice(&s);
    }
}

/// Reads and checks the band table at the start of `p` for a `bwt_n`-byte BWT output, before
/// anything is allocated. Returns the `(raw, coded)` length of each band and the table size.
fn parse_band_table(p: &[u8], bwt_n: usize) -> Result<(Vec<(usize, usize)>, usize)> {
    let bad = |msg: &str| Error::CorruptStream(msg.to_string());
    let k = usize::from(*p.first().ok_or_else(|| bad("corrupt band table"))?);
    if !(2..=MAX_BANDS).contains(&k) || k > bwt_n / MIN_BAND_BYTES {
        return Err(bad("invalid band count"));
    }
    let table_len = 1 + 8 * k;
    let Some(table) = p.get(1..table_len) else {
        return Err(bad("corrupt band table"));
    };
    let bands: Vec<(usize, usize)> = table
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| (get_u32(e) as usize, get_u32(&e[4..]) as usize))
        .collect();
    let raw_sum: u64 = bands.iter().map(|&(r, _)| r as u64).sum();
    let coded_sum: u64 = bands.iter().map(|&(_, c)| c as u64).sum();
    if bands.iter().any(|&(r, c)| r == 0 || c == 0)
        || raw_sum != bwt_n as u64
        || coded_sum != (p.len() - table_len) as u64
    {
        return Err(bad("invalid band lengths"));
    }
    Ok((bands, table_len))
}

/// Decodes the bands of `inp` (the streams after the table) into `l`, helped by `spare`.
fn decode_bands(inp: &[u8], bands: &[(usize, usize)], l: &mut [u8], spare: &SpareThreads) -> bool {
    let mut jobs = Vec::with_capacity(bands.len());
    let (mut inp, mut out) = (inp, l);
    for &(raw, coded) in bands {
        let (src, rest_in) = inp.split_at(coded);
        let (dst, rest_out) = std::mem::take(&mut out).split_at_mut(raw);
        jobs.push(Mutex::new(Some((src, dst))));
        (inp, out) = (rest_in, rest_out);
    }
    let ok = run_bands(jobs.len(), spare, |i| {
        let job = lock_mutex(&jobs[i]).take();
        job.is_some_and(|(src, dst)| bwt_cm_ultra_decode(src, dst))
    });
    ok.into_iter().all(|b| b)
}

/// Most threads that help one forward BWT: more save no time. With them it holds 2 MB more than
/// alone, which `encode_reservation` covers.
const BWT_FORWARD_HELPERS: usize = 3;
/// Shortest BWT input worth helpers. The 4 MiB segments of levels 1 to 7 are left alone: sorting
/// them on four threads slows the rest of the archive down by more than it saves.
const BWT_FORWARD_MT_MIN: usize = 5 << 20;

/// BWT and entropy stages of one block of `p`. `src` is the pre-filtered and/or LZP form of
/// `p` when one applies (`cur_n` bytes after the pre-filter), freed after the BWT. Falls back
/// to a stored block when coding does not shrink `p`. `bands` holds the threads to take for the
/// BWT, and for the entropy bands the ultra CM stage may be cut into (bounded segments only).
#[allow(clippy::too_many_arguments)]
fn code_block(
    p: &[u8],
    src: Option<Vec<u8>>,
    filter_id: u8,
    cur_n: usize,
    lzp: Option<LzpHeader>,
    level: i32,
    bwt_lim: Option<&BwtLimiter>,
    bands: Option<&SpareThreads>,
) -> Vec<u8> {
    let n = p.len();
    let (l_buf, bres) = {
        let _permit = bwt_lim.map(BwtLimiter::acquire);
        let text = src.as_deref().unwrap_or(p);
        let helpers = bands
            .filter(|_| text.len() >= BWT_FORWARD_MT_MIN)
            .map_or_else(Vec::new, |spare| spare.take_up_to(BWT_FORWARD_HELPERS));
        bwt_forward_with_threads(text, 1 + helpers.len())
    };
    drop(src);
    stage_clock::lap("bwt");
    let bwt_n = l_buf.len();
    stage_clock::num("bwt_n", || bwt_n);
    stage_clock::num("bwt_runs", || l_buf.chunk_by(|a, b| a == b).count());
    stage_clock::lap("count");
    let lzp_flag = u8::from(lzp.is_some());
    let entropy_mode: u8 = if level >= 8 {
        4
    } else if level >= 5 {
        2
    } else {
        1
    };
    let band_plan = bands
        .filter(|_| entropy_mode == 4)
        .map(|spare| (band_count(bwt_n), spare))
        .filter(|&(k, _)| k >= 2);

    // Reserve 9-byte block header in-place to avoid allocating and copying a second Vec.
    // Bands reserve their exact size once coded.
    let mut coded = Vec::with_capacity(if band_plan.is_some() { 64 } else { 9 + bwt_n / 3 + 64 });
    coded.resize(9, 0);
    if filter_id == 2 {
        put_u32(&mut coded, cur_n as u32);
    }
    if let Some(z) = lzp {
        put_u32(&mut coded, bwt_n as u32);
        coded.push(z.esc);
        coded.push(z.hash_bits as u8);
        coded.push(z.min_len);
    }
    put_u32(&mut coded, bres.primary);
    coded.push(bres.num_stripes);
    if bres.num_stripes == 8 {
        for &st in &bres.stripes {
            put_u32(&mut coded, st);
        }
    }
    match (band_plan, entropy_mode) {
        (Some((k, spare)), _) => encode_bands(&l_buf, k, spare, &mut coded),
        (None, 4) => bwt_cm_ultra_encode(&l_buf, &mut coded),
        (None, 2) => bwt_cm_fast_encode(&l_buf, &mut coded),
        _ => qlfc_encode(&l_buf, &mut coded),
    }
    drop(l_buf);
    stage_clock::lap("entropy");
    stage_clock::num("out", || coded.len());
    stage_clock::num("bands", || band_plan.map_or(1, |(k, _)| k));
    let bands_flag = if band_plan.is_some() { BLOCK_FLAG_BANDS } else { 0 };

    let payload_len = coded.len() - 9;
    if payload_len >= n {
        drop(coded);
        let mut blk = Vec::with_capacity(9 + n);
        put_u32(&mut blk, n as u32);
        put_u32(&mut blk, n as u32);
        blk.push(0); // stored
        blk.extend_from_slice(p);
        blk
    } else {
        coded[0..4].copy_from_slice(&(payload_len as u32).to_le_bytes());
        coded[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        coded[8] = filter_id | (lzp_flag << 2) | (entropy_mode << 3) | bands_flag;
        coded
    }
}

fn try_alloc_zeroed(len: usize, msg: &'static str) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::CorruptStream(msg.into()))?;
    v.resize(len, 0);
    Ok(v)
}

fn validate_block_header(comp: usize, raw: usize, flags: u8) -> Result<()> {
    // UB v3 writers never set bits 6-7; entropy bands live in bounded segments only.
    if flags & 0xC0 != 0 {
        return Err(Error::Unsupported("unsupported block flags".into()));
    }
    let entropy = (flags >> 3) & 7;
    if !(entropy == 0 || entropy == 1 || entropy == 2 || entropy == 4) {
        return Err(Error::Unsupported(
            "unsupported block entropy mode".into(),
        ));
    }
    if entropy == 0 && comp != raw {
        return Err(Error::CorruptStream("corrupt stored block".into()));
    }
    if entropy != 0 && raw > 0 && comp < 5 {
        return Err(Error::CorruptStream("corrupt bwt block header".into()));
    }
    Ok(())
}

fn decompress_block(
    payload: &[u8],
    flags: u8,
    out: &mut [u8],
    bwt_lim: Option<&BwtLimiter>,
    spare: &SpareThreads,
) -> Result<()> {
    let _clock = stage_clock::start("cb_decode");
    let raw_size = out.len();
    let comp_size = payload.len();
    stage_clock::num("n", || raw_size);
    stage_clock::num("out", || comp_size);
    let filter_id = flags & 3;
    let has_lzp = (flags & 4) != 0;
    let has_bands = (flags & BLOCK_FLAG_BANDS) != 0;
    let entropy = (flags >> 3) & 7;

    if flags & 0x80 != 0 || (entropy == 0 && has_bands) {
        return Err(Error::Unsupported("unsupported block flags".into()));
    }
    if entropy == 0 {
        if comp_size != raw_size {
            return Err(Error::CorruptStream("corrupt stored block".into()));
        }
        out.copy_from_slice(payload);
        return Ok(());
    }
    if !(entropy == 1 || entropy == 2 || entropy == 4) {
        return Err(Error::Unsupported("unsupported block entropy mode".into()));
    }

    let mut off = 0usize;
    let mut cur_n = raw_size;
    if filter_id == 2 {
        if comp_size < 4 {
            return Err(Error::CorruptStream("corrupt wrt header".into()));
        }
        cur_n = get_u32(&payload[0..4]) as usize;
        off = 4;
        if cur_n == 0 || cur_n > raw_size {
            return Err(Error::CorruptStream("invalid wrt size".into()));
        }
    }

    let mut bwt_n = cur_n;
    let mut lzp_esc = 0u8;
    let mut lzp_hbits = 0i32;
    let mut lzp_minlen = 0u8;
    if has_lzp {
        if comp_size < off + 7 {
            return Err(Error::CorruptStream("corrupt lzp header".into()));
        }
        bwt_n = get_u32(&payload[off..off + 4]) as usize;
        lzp_esc = payload[off + 4];
        lzp_hbits = payload[off + 5] as i32;
        lzp_minlen = payload[off + 6];
        off += 7;
        if bwt_n == 0 || bwt_n > cur_n {
            return Err(Error::CorruptStream("invalid lzp size".into()));
        }
    }

    if comp_size < off + 5 {
        return Err(Error::CorruptStream("corrupt bwt block header".into()));
    }
    let mut bres = BwtResult {
        primary: get_u32(&payload[off..off + 4]),
        num_stripes: payload[off + 4],
        stripes: [0; 7],
    };
    off += 5;
    if bres.num_stripes == 8 {
        if comp_size < off + 28 {
            return Err(Error::CorruptStream("corrupt bwt stripe header".into()));
        }
        for st in &mut bres.stripes {
            *st = get_u32(&payload[off..off + 4]);
            off += 4;
        }
    } else if bres.num_stripes != 1 {
        return Err(Error::CorruptStream("invalid bwt stripe count".into()));
    }

    // Entropy bands (ultra CM only): the table is checked against `bwt_n` and the payload
    // length before the BWT output is allocated.
    let bands = if has_bands {
        if entropy != 4 {
            return Err(Error::CorruptStream("entropy bands with a non-ultra coder".into()));
        }
        let (bands, table_len) = parse_band_table(&payload[off..], bwt_n)?;
        off += table_len;
        Some(bands)
    } else {
        None
    };

    let mut l_buf = vec![0u8; bwt_n];
    let ent_in = &payload[off..];
    let dec_ok = match (&bands, entropy) {
        (Some(b), _) => decode_bands(ent_in, b, &mut l_buf, spare),
        (None, 4) => bwt_cm_ultra_decode(ent_in, &mut l_buf),
        (None, 2) => bwt_cm_fast_decode(ent_in, &mut l_buf),
        _ => qlfc_decode(ent_in, &mut l_buf),
    };
    stage_clock::lap("entropy");
    if !dec_ok {
        return Err(Error::CorruptStream("corrupt entropy stream".into()));
    }

    // Undo BWT (bounded by BwtLimiter) -> optional LZP -> optional Fast-WRT / E8E9
    let mut stage_buf: Vec<u8> = Vec::new();
    let inv_ok = {
        let _permit = bwt_lim.map(BwtLimiter::acquire);
        // Cap inverse-BWT helpers by block size (small blocks saturate near 4T) and fair share.
        let bwt_max_helpers = if bwt_n <= 4 << 20 {
            3
        } else if bwt_n <= 16 << 20 {
            5
        } else {
            7
        };
        let helpers = spare.take_up_to(bwt_max_helpers);
        let threads = 1 + helpers.len();
        if !has_lzp && filter_id != 2 {
            bwt_inverse_with_threads(&l_buf, &bres, out, threads)
        } else {
            stage_buf.resize(bwt_n, 0);
            bwt_inverse_with_threads(&l_buf, &bres, &mut stage_buf, threads)
        }
    };
    drop(l_buf);
    stage_clock::lap("bwt");
    if !inv_ok {
        return Err(Error::CorruptStream("corrupt bwt inverse".into()));
    }

    if has_lzp {
        if filter_id == 2 {
            let mut wrt_buf = vec![0u8; cur_n];
            if !lzp_decode(&stage_buf, &mut wrt_buf, lzp_hbits, lzp_minlen, lzp_esc) {
                return Err(Error::CorruptStream("corrupt lzp stream".into()));
            }
            stage_buf = wrt_buf;
        } else if !lzp_decode(&stage_buf, out, lzp_hbits, lzp_minlen, lzp_esc) {
            return Err(Error::CorruptStream("corrupt lzp stream".into()));
        }
        stage_clock::lap("lzp");
    }

    if filter_id == 2 {
        if !fast_wrt_decode(&stage_buf, out) {
            return Err(Error::CorruptStream("corrupt wrt stream".into()));
        }
    } else if filter_id == 1 {
        e8e9_inverse(out);
    }
    if filter_id != 0 {
        stage_clock::lap("filter");
    }

    Ok(())
}

pub fn compress(data: &[u8], level: i32, threads: usize) -> Vec<u8> {
    let n = data.len();
    let crc = crc32(data);
    let repr = repr::auto_repr_encode_opt(data, repr::CODEC_BWT, level);
    let (repr_id, staged_vec) = match repr {
        Some((rid, v)) => (rid, Some(v)),
        None => (0u8, None),
    };
    let src: &[u8] = staged_vec.as_deref().unwrap_or(data);
    compress_staged(src, n, crc, repr_id, level, threads)
}

pub fn compress_owned(data: Vec<u8>, level: i32, threads: usize) -> Vec<u8> {
    let threads = crate::worker_count(threads);
    let n = data.len();
    let crc = crc32(&data);
    let (repr_id, src_vec) =
        repr::auto_repr_encode_owned(data, repr::CODEC_BWT, level, threads);
    compress_staged(&src_vec, n, crc, repr_id, level, threads)
}

fn compress_staged(src: &[u8], n: usize, crc: u32, repr_id: u8, level: i32, threads: usize) -> Vec<u8> {
    let level = level.clamp(1, 9);
    let threads = crate::worker_count(threads);
    let sn = src.len();
    let bs = level_block_size(level);
    let mut blk_spans: Vec<(usize, usize)> = Vec::new();
    if repr_id == repr::REPR_TAR
        && let Some(spans) = repr::tar_repr::find_group_spans(src)
    {
        for (goff, glen) in spans {
            let mut sub = 0usize;
            while sub < glen {
                let chunk = (bs as usize).min(glen - sub);
                blk_spans.push((goff + sub, chunk));
                sub += chunk;
            }
        }
    }
    if blk_spans.is_empty() {
        let mut off = 0usize;
        while off < sn {
            let chunk = (bs as usize).min(sn - off);
            blk_spans.push((off, chunk));
            off += chunk;
        }
    }
    let num_blocks = blk_spans.len();

    let ver: u8 = UB_VERSION;
    let mut out = Vec::with_capacity(UB_HEADER_SIZE + num_blocks * 9 + sn / 3);
    out.push(b'U');
    out.push(b'B');
    out.push(ver);
    out.push((repr_id & 0x0F) << 1);
    put_u64(&mut out, n as u64);
    put_u32(&mut out, crc);
    put_u32(&mut out, bs);
    put_u32(&mut out, num_blocks as u32);

    let nthreads = if num_blocks > 1 && threads > 1 {
        threads.min(num_blocks)
    } else {
        1
    };

    if nthreads <= 1 {
        for &(boff, blen) in &blk_spans {
            let blk = compress_block(&src[boff..boff + blen], level, None);
            out.extend_from_slice(&blk);
        }
    } else {
        struct SharedOut<'a> {
            blks: Vec<Option<Vec<u8>>>,
            next_out: usize,
            out: &'a mut Vec<u8>,
        }
        let shared = Mutex::new(SharedOut {
            blks: vec![None; num_blocks],
            next_out: 0,
            out: &mut out,
        });
        let next_blk = AtomicUsize::new(0);
        let spans_ref = &blk_spans;
        let bwt_lim = BwtLimiter::new(MAX_CONCURRENT_BWT);
        let lim_opt = (nthreads > MAX_CONCURRENT_BWT).then_some(&bwt_lim);

        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| loop {
                    let b = next_blk.fetch_add(1, Ordering::Relaxed);
                    if b >= num_blocks {
                        break;
                    }
                    let (boff, blen) = spans_ref[b];
                    let blk = compress_block(&src[boff..boff + blen], level, lim_opt);
                    let mut guard = lock_mutex(&shared);
                    guard.blks[b] = Some(blk);
                    while guard.next_out < num_blocks {
                        let idx = guard.next_out;
                        if let Some(ready) = guard.blks[idx].take() {
                            guard.out.extend_from_slice(&ready);
                            guard.next_out += 1;
                        } else {
                            break;
                        }
                    }
                });
            }
        });
    }

    // Whole-file stored fallback if incompressible
    if out.len() >= UB_HEADER_SIZE + n {
        let orig_buf;
        let orig: &[u8] = if repr_id != 0 {
            orig_buf = repr::auto_repr_decode(repr_id, src).unwrap_or_else(|_| src.to_vec());
            &orig_buf
        } else {
            src
        };
        out.truncate(UB_HEADER_SIZE);
        out[3] = 1; // stored
        for b in &mut out[16..24] {
            *b = 0;
        }
        out.extend_from_slice(orig);
    }
    out
}

struct BlkDesc {
    in_off: usize,
    comp: usize,
    raw: usize,
    bflags: u8,
}

/// What the ceiling errors call the archive.
const UB_ARCHIVE: &str = "this UB archive";

/// Most heap that `workers` threads hold inside [`decompress_block`], for blocks that decode
/// to `raw` bytes at most.
///
/// Inverting the BWT takes the most: its input, its output when another stage follows, one
/// `u32` per byte, and up to 11 MB of libsais tables on eight threads. The other stages stay
/// under two buffers and 16 MiB: the LZP table has 2^22 entries at most, and the entropy
/// decoders less. `BwtLimiter` lets `MAX_CONCURRENT_BWT` workers invert at a time.
fn block_work_bytes(workers: usize, raw: usize) -> usize {
    const TABLES: usize = 16 << 20;
    let inverting = workers.min(MAX_CONCURRENT_BWT);
    let bwt = raw.saturating_mul(6).saturating_add(TABLES);
    let other = raw.saturating_mul(2).saturating_add(TABLES);
    bwt.saturating_mul(inverting).saturating_add(other.saturating_mul(workers - inverting))
}

/// [`decompress_with_limit`] without a ceiling.
pub fn decompress(data: &[u8], threads: usize) -> Result<Vec<u8>> {
    decompress_with_limit(data, threads, usize::MAX)
}

/// Decodes a UB archive on `threads` workers, or on fewer when that is what keeps the heap
/// of the call, `data` included, within `max_mem_bytes`.
///
/// # Errors
/// [`Error::InvalidInput`] when a single worker needs more. The message names the size.
pub fn decompress_with_limit(
    data: &[u8],
    threads: usize,
    max_mem_bytes: usize,
) -> Result<Vec<u8>> {
    let n = data.len();
    if n < UB_HEADER_SIZE || data[0] != b'U' || data[1] != b'B' {
        return Err(Error::CorruptStream("not a UB file".into()));
    }
    if data[2] != UB_VERSION {
        return Err(Error::Unsupported("unsupported UB version".into()));
    }
    let flags = data[3];
    let orig_size = usize::try_from(get_u64(&data[4..12]))
        .map_err(|_| Error::CorruptStream("corrupt UB header".into()))?;
    let orig_crc = get_u32(&data[12..16]);

    if (flags & 1) != 0 {
        if n - UB_HEADER_SIZE != orig_size {
            return Err(Error::CorruptStream("corrupt stored UB payload".into()));
        }
        crate::check_ceiling(UB_ARCHIVE, n.saturating_add(orig_size), max_mem_bytes)?;
        let out = data[UB_HEADER_SIZE..].to_vec();
        if crc32(&out) != orig_crc {
            return Err(Error::CorruptStream("CRC mismatch".into()));
        }
        return Ok(out);
    }

    let repr_id = (flags >> 1) & 0x0F;

    let num_blocks = get_u32(&data[20..24]) as usize;
    if num_blocks > (n - UB_HEADER_SIZE) / 9 {
        return Err(Error::CorruptStream("corrupt UB block count".into()));
    }
    // The block whose header starts at `pos`. The next one starts after its payload.
    let block_at = |pos: usize| -> Result<BlkDesc> {
        if pos + 9 > n {
            return Err(Error::CorruptStream("truncated UB block header".into()));
        }
        let comp = get_u32(&data[pos..pos + 4]) as usize;
        let raw = get_u32(&data[pos + 4..pos + 8]) as usize;
        let bflags = data[pos + 8];
        let in_off = pos + 9;
        if comp > n - in_off {
            return Err(Error::CorruptStream("truncated UB block payload".into()));
        }
        validate_block_header(comp, raw, bflags)?;
        Ok(BlkDesc { in_off, comp, raw, bflags })
    };
    // Read every block header first: the largest block says what a worker needs.
    let mut in_pos = UB_HEADER_SIZE;
    let mut staged_size = 0usize;
    let mut max_raw = 0usize;
    for _ in 0..num_blocks {
        let d = block_at(in_pos)?;
        staged_size = staged_size
            .checked_add(d.raw)
            .ok_or_else(|| Error::CorruptStream("UB size overflow".into()))?;
        max_raw = max_raw.max(d.raw);
        in_pos = d.in_off + d.comp;
    }
    if in_pos != n {
        return Err(Error::CorruptStream("UB trailing bytes".into()));
    }
    if repr_id == 0 && staged_size != orig_size {
        return Err(Error::CorruptStream("UB size mismatch".into()));
    }

    let threads = crate::worker_count(threads);
    type Job<'a> = (&'a BlkDesc, &'a mut [u8]);
    let table = num_blocks.saturating_mul(size_of::<BlkDesc>() + size_of::<Job>());
    let need = |workers: usize| {
        let decode = block_work_bytes(workers, max_raw);
        // Undoing the transform holds its input and its output, once the workers are gone.
        let undo = if repr_id != 0 { orig_size } else { 0 };
        // The archive, its two block tables and its output.
        n.saturating_add(table).saturating_add(staged_size).saturating_add(decode.max(undo))
    };
    let nthreads = crate::workers_within(UB_ARCHIVE, threads.min(num_blocks), max_mem_bytes, need)?;

    let mut descs = Vec::with_capacity(num_blocks);
    let mut in_pos = UB_HEADER_SIZE;
    for _ in 0..num_blocks {
        let d = block_at(in_pos)?;
        in_pos = d.in_off + d.comp;
        descs.push(d);
    }
    let mut out = try_alloc_zeroed(staged_size, "UB output allocation failed")?;

    if nthreads <= 1 {
        let bwt_threads = if num_blocks == 1 { threads } else { 1 };
        let mut out_off = 0usize;
        for d in &descs {
            decompress_block(
                &data[d.in_off..d.in_off + d.comp],
                d.bflags,
                &mut out[out_off..out_off + d.raw],
                None,
                &spare_beside_caller(bwt_threads),
            )?;
            out_off += d.raw;
        }
    } else {
        let mut slices: Vec<Job> = Vec::with_capacity(num_blocks);
        let mut rest = &mut out[..];
        for d in &descs {
            let (head, tail) = rest.split_at_mut(d.raw);
            slices.push((d, head));
            rest = tail;
        }
        let work = Mutex::new(slices);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        let bwt_lim = BwtLimiter::new(MAX_CONCURRENT_BWT);
        let lim_opt = (nthreads > MAX_CONCURRENT_BWT).then_some(&bwt_lim);

        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let item = { lock_mutex(&work).pop() };
                    let Some((d, dst)) = item else { break };
                    if let Err(e) =
                        decompress_block(&data[d.in_off..d.in_off + d.comp], d.bflags, dst, lim_opt, &SpareThreads::new(0))
                    {
                        let mut err_guard = lock_mutex(&first_err);
                        if err_guard.is_none() {
                            *err_guard = Some(e);
                        }
                        failed.store(true, Ordering::Relaxed);
                        break;
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
    }

    let out = if repr_id != 0 {
        let dec = repr::auto_repr_decode_bounded(repr_id, out, orig_size)?;
        if dec.len() != orig_size {
            return Err(Error::CorruptStream("UB repr size mismatch".into()));
        }
        dec
    } else {
        out
    };
    if crc32(&out) != orig_crc {
        return Err(Error::CorruptStream("CRC mismatch".into()));
    }
    Ok(out)
}

fn read_chunk<R: Read>(r: &mut R, buf: &mut Vec<u8>, max_len: usize) -> Result<usize> {
    buf.clear();
    if buf.capacity() < max_len {
        buf.reserve(max_len - buf.capacity());
    }
    let mut got = 0usize;
    let mut tmp = [0u8; 65536];
    while got < max_len {
        let want = (max_len - got).min(tmp.len());
        match r.read(&mut tmp[..want]) {
            Ok(0) => break,
            Ok(k) => {
                buf.extend_from_slice(&tmp[..k]);
                got += k;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(io_err("read error", e)),
        }
    }
    Ok(got)
}

/// Stream-compress a file into a 100% wire-compatible UB container (`repr_id == 0`),
/// keeping memory bounded to O(`threads * block_size`) and `BwtLimiter(2)`, then
/// patching the 24-byte UB header via `seek(0)`.
pub fn compress_file_streaming(
    in_path: &str,
    out_path: &str,
    level: i32,
    threads: usize,
) -> Result<(u64, u64)> {
    let level = level.clamp(1, 9);
    let threads = crate::worker_count(threads);
    let bs = level_block_size(level) as usize;
    let ver: u8 = UB_VERSION;

    let in_file = File::open(in_path).map_err(|e| io_err(format_args!("open {in_path}"), e))?;
    let mut reader = BufReader::with_capacity(STREAM_IO_BUF, in_file);
    let out_file =
        File::create(out_path).map_err(|e| io_err(format_args!("create {out_path}"), e))?;
    let mut writer = BufWriter::with_capacity(STREAM_IO_BUF, out_file);

    // Write 24-byte placeholder UB header (patched via seek(0) at completion).
    let mut hdr = [0u8; UB_HEADER_SIZE];
    hdr[0] = b'U';
    hdr[1] = b'B';
    hdr[2] = ver;
    hdr[3] = 0; // repr_id == 0, not stored
    writer
        .write_all(&hdr)
        .map_err(|e| io_err("write header", e))?;

    let mut total_in = 0u64;
    let mut total_out = UB_HEADER_SIZE as u64;
    let mut crc = 0u32;
    let mut num_blocks = 0u32;

    if threads <= 1 {
        let mut buf = Vec::with_capacity(bs);
        loop {
            let k = read_chunk(&mut reader, &mut buf, bs)?;
            if k == 0 {
                break;
            }
            crc = crc32_update(crc, &buf);
            total_in += k as u64;
            let blk = compress_block(&buf, level, None);
            writer
                .write_all(&blk)
                .map_err(|e| io_err("write block", e))?;
            total_out += blk.len() as u64;
            num_blocks = num_blocks
                .checked_add(1)
                .ok_or_else(|| Error::InvalidInput("UB block count overflow".into()))?;
        }
    } else {
        struct PipeState {
            in_queue: VecDeque<(usize, Vec<u8>)>,
            ready_out: BTreeMap<usize, Vec<u8>>,
            in_flight: usize,
            eof: bool,
            err: Option<Error>,
        }
        let state = Mutex::new(PipeState {
            in_queue: VecDeque::with_capacity(threads),
            ready_out: BTreeMap::new(),
            in_flight: 0,
            eof: false,
            err: None,
        });
        let cv_work = Condvar::new();
        let cv_main = Condvar::new();
        let bwt_lim = BwtLimiter::new(MAX_CONCURRENT_BWT);
        let lim_opt = (threads > MAX_CONCURRENT_BWT).then_some(&bwt_lim);
        let mut write_err: Option<Error> = None;
        let stop = || {
            let mut g = lock_mutex(&state);
            g.err = Some(Error::Io(std::io::Error::other("a UB encoder thread panicked")));
            g.eof = true;
            cv_work.notify_all();
            cv_main.notify_all();
        };

        std::thread::scope(|s| {
            let _end = crate::EndOnPanic(&stop);
            for _ in 0..threads {
                s.spawn(|| loop {
                    let _end = crate::EndOnPanic(&stop);
                    let job = {
                        let mut g = lock_mutex(&state);
                        loop {
                            if let Some(j) = g.in_queue.pop_front() {
                                break Some(j);
                            }
                            if g.eof {
                                break None;
                            }
                            g = wait_cv(&cv_work, g);
                        }
                    };
                    let Some((blk_id, chunk)) = job else { break };
                    #[cfg(test)]
                    crate::pipeline_tests::hit(in_path, blk_id);
                    let blk = compress_block(&chunk, level, lim_opt);
                    drop(chunk);
                    let mut g = lock_mutex(&state);
                    g.ready_out.insert(blk_id, blk);
                    cv_main.notify_one();
                });
            }

            let mut next_in_id = 0usize;
            let mut next_write_id = 0usize;

            let drain_ready = |g: &mut PipeState,
                               w: &mut BufWriter<File>,
                               tot_out: &mut u64,
                               nwid: &mut usize|
             -> Result<()> {
                if let Some(e) = g.err.take() {
                    return Err(e);
                }
                while let Some(blk) = g.ready_out.remove(nwid) {
                    g.in_flight -= 1;
                    w.write_all(&blk).map_err(|e| io_err("write block", e))?;
                    *tot_out += blk.len() as u64;
                    *nwid += 1;
                }
                Ok(())
            };

            loop {
                // Wait until in-flight window has room, draining ordered outputs first.
                {
                    let mut g = lock_mutex(&state);
                    loop {
                        if let Err(e) = drain_ready(&mut g, &mut writer, &mut total_out, &mut next_write_id) {
                            write_err = Some(e);
                            g.eof = true;
                            cv_work.notify_all();
                            return;
                        }
                        if g.in_flight < threads {
                            break;
                        }
                        g = wait_cv(&cv_main, g);
                    }
                }

                let mut chunk = Vec::new();
                match read_chunk(&mut reader, &mut chunk, bs) {
                    Ok(0) => break,
                    Ok(k) => {
                        crc = crc32_update(crc, &chunk);
                        total_in += k as u64;
                        let Some(nb) = num_blocks.checked_add(1) else {
                            write_err = Some(Error::InvalidInput(
                                "UB block count overflow".into(),
                            ));
                            let mut g = lock_mutex(&state);
                            g.eof = true;
                            cv_work.notify_all();
                            return;
                        };
                        num_blocks = nb;
                        let blk_id = next_in_id;
                        next_in_id += 1;
                        let mut g = lock_mutex(&state);
                        g.in_queue.push_back((blk_id, chunk));
                        g.in_flight += 1;
                        cv_work.notify_one();
                    }
                    Err(e) => {
                        write_err = Some(e);
                        let mut g = lock_mutex(&state);
                        g.eof = true;
                        cv_work.notify_all();
                        return;
                    }
                }
            }

            // Signal EOF and drain all remaining blocks in exact order.
            let mut g = lock_mutex(&state);
            g.eof = true;
            cv_work.notify_all();
            while next_write_id < next_in_id {
                if let Err(e) = drain_ready(&mut g, &mut writer, &mut total_out, &mut next_write_id) {
                    write_err = Some(e);
                    return;
                }
                if next_write_id < next_in_id {
                    g = wait_cv(&cv_main, g);
                }
            }
        });
        if let Some(e) = write_err {
            return Err(e);
        }
    }

    writer.flush().map_err(|e| io_err("flush output", e))?;
    let mut out_file = writer
        .into_inner()
        .map_err(|e| io_err("flush output", e.into_error()))?;
    hdr[4..12].copy_from_slice(&total_in.to_le_bytes());
    hdr[12..16].copy_from_slice(&crc.to_le_bytes());
    hdr[16..20].copy_from_slice(&(bs as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&num_blocks.to_le_bytes());
    out_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| io_err("seek header", e))?;
    out_file
        .write_all(&hdr)
        .map_err(|e| io_err("patch header", e))?;
    out_file.flush().map_err(|e| io_err("flush header", e))?;

    Ok((total_in, total_out))
}

/// Walks the block headers of a UB file.
#[derive(Clone, Copy)]
struct BlockWalk {
    /// Bytes of the file after the last block read.
    rem_in: u64,
    /// Bytes of the declared original size that the blocks read so far do not cover.
    rem_out: u64,
}

impl BlockWalk {
    /// Coded size, raw size and flags of the next block, whose payload follows in `reader`.
    fn next(&mut self, reader: &mut impl Read) -> Result<(usize, usize, u8)> {
        let mut bh = [0u8; 9];
        reader
            .read_exact(&mut bh)
            .map_err(|e| eof_or_io("truncated UB block header", e))?;
        let (comp, raw, bflags) = (get_u32(&bh[0..4]), get_u32(&bh[4..8]), bh[8]);
        self.rem_in = self
            .rem_in
            .checked_sub(9 + u64::from(comp))
            .ok_or_else(|| Error::CorruptStream("truncated UB block payload".into()))?;
        self.rem_out = self
            .rem_out
            .checked_sub(u64::from(raw))
            .ok_or_else(|| Error::CorruptStream("UB size mismatch".into()))?;
        validate_block_header(comp as usize, raw as usize, bflags)?;
        Ok((comp as usize, raw as usize, bflags))
    }

    /// Checks that the blocks read account for the whole file and the whole output.
    fn end(self) -> Result<()> {
        if self.rem_in != 0 {
            return Err(Error::CorruptStream("UB trailing bytes".into()));
        }
        if self.rem_out != 0 {
            return Err(Error::CorruptStream("UB size mismatch".into()));
        }
        Ok(())
    }
}

/// [`decompress_file_streaming_with_limit`] without a ceiling.
pub fn decompress_file_streaming(
    in_path: &str,
    out_path: &str,
    threads: usize,
) -> Result<Option<(u64, u64)>> {
    decompress_file_streaming_with_limit(in_path, out_path, threads, usize::MAX)
}

/// Stream-decompress a UB v3 file when `repr_id == 0`.
/// Returns `Ok(None)` if the archive uses a whole-file representation (`repr_id != 0`),
/// signaling the caller to fall back to in-memory `decompress_with_limit`.
///
/// It takes fewer workers than `threads` when that is what keeps its heap within
/// `max_mem_bytes`. All the block headers are read before `out_path` is created.
///
/// # Errors
/// [`Error::InvalidInput`] when a single worker needs more. The message names the size.
pub fn decompress_file_streaming_with_limit(
    in_path: &str,
    out_path: &str,
    threads: usize,
    max_mem_bytes: usize,
) -> Result<Option<(u64, u64)>> {
    let create = || File::create(out_path).map_err(|e| io_err(format_args!("create {out_path}"), e));
    decompress_file_streaming_into(in_path, create, threads, max_mem_bytes)
}

/// [`decompress_file_streaming_with_limit`] into what `create` returns, which is called only once
/// there is something to write: for a caller that has its output file open. What was written stays
/// in it after an error.
///
/// # Errors
/// As [`decompress_file_streaming_with_limit`].
pub fn decompress_file_streaming_into<W: Write>(
    in_path: &str,
    create: impl FnOnce() -> Result<W>,
    threads: usize,
    max_mem_bytes: usize,
) -> Result<Option<(u64, u64)>> {
    let in_file = File::open(in_path).map_err(|e| io_err(format_args!("open {in_path}"), e))?;
    let in_len = in_file
        .metadata()
        .map_err(|e| io_err(format_args!("stat {in_path}"), e))?
        .len();
    let mut reader = BufReader::with_capacity(STREAM_IO_BUF, in_file);

    let mut hdr = [0u8; UB_HEADER_SIZE];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| eof_or_io("not a UB file", e))?;
    if hdr[0] != b'U' || hdr[1] != b'B' {
        return Err(Error::CorruptStream("not a UB file".into()));
    }
    if hdr[2] != UB_VERSION {
        return Err(Error::Unsupported("unsupported UB version".into()));
    }
    let flags = hdr[3];
    let orig_size = get_u64(&hdr[4..12]);
    let orig_crc = get_u32(&hdr[12..16]);
    let repr_id = (flags >> 1) & 0x0F;
    if (flags & 1) == 0 && repr_id != 0 {
        return Ok(None);
    }
    let create = || create().map(|out| BufWriter::with_capacity(STREAM_IO_BUF, out));

    // Whole-file stored UB archive
    if (flags & 1) != 0 {
        if Some(in_len) != (UB_HEADER_SIZE as u64).checked_add(orig_size) {
            return Err(Error::CorruptStream("corrupt stored UB payload".into()));
        }
        crate::check_ceiling(UB_ARCHIVE, 3 * STREAM_IO_BUF, max_mem_bytes)?;
        let mut writer = create()?;
        let mut crc = 0u32;
        let mut rem = orig_size;
        let mut buf = vec![0u8; STREAM_IO_BUF];
        while rem > 0 {
            let want = (rem as usize).min(buf.len());
            reader
                .read_exact(&mut buf[..want])
                .map_err(|e| eof_or_io("corrupt stored UB payload", e))?;
            crc = crc32_update(crc, &buf[..want]);
            writer
                .write_all(&buf[..want])
                .map_err(|e| io_err("write output", e))?;
            rem -= want as u64;
        }
        let mut extra = [0u8; 1];
        if reader.read(&mut extra).map_err(|e| io_err("read trailing check", e))? != 0 {
            return Err(Error::CorruptStream("corrupt stored UB payload".into()));
        }
        if crc != orig_crc {
            return Err(Error::CorruptStream("CRC mismatch".into()));
        }
        writer.flush().map_err(|e| io_err("flush output", e))?;
        return Ok(Some((UB_HEADER_SIZE as u64 + orig_size, orig_size)));
    }

    let num_blocks = get_u32(&hdr[20..24]) as usize;
    let body = in_len.saturating_sub(UB_HEADER_SIZE as u64);
    if (num_blocks as u64) > body / 9 {
        return Err(Error::CorruptStream("corrupt UB block count".into()));
    }

    // Read every block header first: the largest block says what a worker needs. A small
    // buffer of its own hops over the payloads.
    let mut walk = BlockWalk { rem_in: body, rem_out: orig_size };
    let (mut max_comp, mut max_raw) = (0usize, 0usize);
    {
        let mut ahead = walk;
        let mut headers = BufReader::with_capacity(4 << 10, reader.get_ref());
        headers
            .seek(SeekFrom::Start(UB_HEADER_SIZE as u64))
            .map_err(|e| io_err("seek input", e))?;
        for _ in 0..num_blocks {
            let (comp, raw, _) = ahead.next(&mut headers)?;
            headers.seek_relative(comp as i64).map_err(|e| io_err("seek input", e))?;
            max_comp = max_comp.max(comp);
            max_raw = max_raw.max(raw);
        }
        ahead.end()?;
    }
    reader
        .seek(SeekFrom::Start(UB_HEADER_SIZE as u64))
        .map_err(|e| io_err("seek input", e))?;

    let threads = crate::worker_count(threads);
    // As many blocks as workers are in flight, coded and decoded at the worst.
    let need = |workers: usize| {
        max_comp
            .saturating_add(max_raw)
            .saturating_mul(workers)
            .saturating_add(block_work_bytes(workers, max_raw))
            .saturating_add(2 * STREAM_IO_BUF)
    };
    let nthreads = crate::workers_within(UB_ARCHIVE, threads.min(num_blocks), max_mem_bytes, need)?;
    // The headers are read twice: refuse a file that changed in between.
    let mut next_block = |reader: &mut BufReader<File>| match walk.next(reader)? {
        (comp, raw, bflags) if comp <= max_comp && raw <= max_raw => Ok((comp, raw, bflags)),
        _ => Err(Error::CorruptStream("UB size mismatch".into())),
    };

    let mut writer = create()?;
    let mut total_out = 0u64;
    let mut crc = 0u32;

    if nthreads <= 1 {
        let bwt_threads = if num_blocks == 1 { threads } else { 1 };
        let mut comp_buf = try_alloc_zeroed(max_comp, "UB block allocation failed")?;
        let mut raw_buf = try_alloc_zeroed(max_raw, "UB output allocation failed")?;
        for _ in 0..num_blocks {
            let (comp, raw, bflags) = next_block(&mut reader)?;
            let (comp_buf, raw_buf) = (&mut comp_buf[..comp], &mut raw_buf[..raw]);
            reader
                .read_exact(comp_buf)
                .map_err(|e| eof_or_io("truncated UB block payload", e))?;
            decompress_block(comp_buf, bflags, raw_buf, None, &spare_beside_caller(bwt_threads))?;
            crc = crc32_update(crc, raw_buf);
            writer.write_all(raw_buf).map_err(|e| io_err("write output", e))?;
            total_out += raw as u64;
        }
    } else {
        struct DecPipe {
            in_queue: VecDeque<(usize, Vec<u8>, usize, u8)>,
            ready_out: BTreeMap<usize, Vec<u8>>,
            in_flight: usize,
            eof: bool,
            err: Option<Error>,
        }
        let state = Mutex::new(DecPipe {
            in_queue: VecDeque::with_capacity(nthreads),
            ready_out: BTreeMap::new(),
            in_flight: 0,
            eof: false,
            err: None,
        });
        let cv_work = Condvar::new();
        let cv_main = Condvar::new();
        let bwt_lim = BwtLimiter::new(MAX_CONCURRENT_BWT);
        let lim_opt = (nthreads > MAX_CONCURRENT_BWT).then_some(&bwt_lim);
        let mut main_err: Option<Error> = None;
        let stop = || {
            let mut g = lock_mutex(&state);
            g.err = Some(Error::CorruptStream("a UB decoder thread panicked".into()));
            g.eof = true;
            cv_work.notify_all();
            cv_main.notify_all();
        };

        std::thread::scope(|s| {
            let _end = crate::EndOnPanic(&stop);
            for _ in 0..nthreads {
                s.spawn(|| loop {
                    let _end = crate::EndOnPanic(&stop);
                    let job = {
                        let mut g = lock_mutex(&state);
                        loop {
                            if g.err.is_some() {
                                break None;
                            }
                            if let Some(j) = g.in_queue.pop_front() {
                                break Some(j);
                            }
                            if g.eof {
                                break None;
                            }
                            g = wait_cv(&cv_work, g);
                        }
                    };
                    let Some((blk_id, comp_buf, raw_len, bflags)) = job else {
                        break;
                    };
                    #[cfg(test)]
                    crate::pipeline_tests::hit(in_path, blk_id);
                    let res = match try_alloc_zeroed(raw_len, "UB output allocation failed") {
                        Ok(mut raw_buf) => decompress_block(&comp_buf, bflags, &mut raw_buf, lim_opt, &SpareThreads::new(0))
                            .map(|()| raw_buf),
                        Err(e) => Err(e),
                    };
                    drop(comp_buf);
                    let mut g = lock_mutex(&state);
                    match res {
                        Ok(raw_buf) => {
                            g.ready_out.insert(blk_id, raw_buf);
                        }
                        Err(e) => {
                            if g.err.is_none() {
                                g.err = Some(e);
                            }
                            cv_work.notify_all();
                        }
                    }
                    cv_main.notify_one();
                });
            }

            let mut next_write_id = 0usize;

            let drain_ready = |g: &mut DecPipe,
                               w: &mut BufWriter<W>,
                               c: &mut u32,
                               tot_out: &mut u64,
                               nwid: &mut usize|
             -> Result<()> {
                if let Some(e) = g.err.take() {
                    return Err(e);
                }
                while let Some(raw_buf) = g.ready_out.remove(nwid) {
                    g.in_flight -= 1;
                    *c = crc32_update(*c, &raw_buf);
                    w.write_all(&raw_buf).map_err(|e| io_err("write output", e))?;
                    *tot_out += raw_buf.len() as u64;
                    *nwid += 1;
                }
                Ok(())
            };

            for blk_id in 0..num_blocks {
                {
                    let mut g = lock_mutex(&state);
                    loop {
                        if let Err(e) = drain_ready(
                            &mut g,
                            &mut writer,
                            &mut crc,
                            &mut total_out,
                            &mut next_write_id,
                        ) {
                            main_err = Some(e);
                            g.eof = true;
                            cv_work.notify_all();
                            return;
                        }
                        if g.in_flight < nthreads {
                            break;
                        }
                        g = wait_cv(&cv_main, g);
                    }
                }

                let (comp, raw, bflags) = match next_block(&mut reader) {
                    Ok(block) => block,
                    Err(e) => {
                        main_err = Some(e);
                        let mut g = lock_mutex(&state);
                        g.eof = true;
                        cv_work.notify_all();
                        return;
                    }
                };
                let mut comp_buf = match try_alloc_zeroed(comp, "UB block allocation failed") {
                    Ok(v) => v,
                    Err(e) => {
                        main_err = Some(e);
                        let mut g = lock_mutex(&state);
                        g.eof = true;
                        cv_work.notify_all();
                        return;
                    }
                };
                if let Err(e) = reader.read_exact(&mut comp_buf) {
                    main_err = Some(eof_or_io("truncated UB block payload", e));
                    let mut g = lock_mutex(&state);
                    g.eof = true;
                    cv_work.notify_all();
                    return;
                }

                let mut g = lock_mutex(&state);
                g.in_queue.push_back((blk_id, comp_buf, raw, bflags));
                g.in_flight += 1;
                cv_work.notify_one();
            }

            let mut g = lock_mutex(&state);
            g.eof = true;
            cv_work.notify_all();
            while next_write_id < num_blocks {
                if let Err(e) = drain_ready(
                    &mut g,
                    &mut writer,
                    &mut crc,
                    &mut total_out,
                    &mut next_write_id,
                ) {
                    main_err = Some(e);
                    return;
                }
                if next_write_id < num_blocks {
                    g = wait_cv(&cv_main, g);
                }
            }
        });
        if let Some(e) = main_err {
            return Err(e);
        }
    }

    if total_out != orig_size {
        return Err(Error::CorruptStream("UB size mismatch".into()));
    }
    if crc != orig_crc {
        return Err(Error::CorruptStream("CRC mismatch".into()));
    }
    writer.flush().map_err(|e| io_err("flush output", e))?;
    Ok(Some((in_len, total_out)))
}

/// Budgeted Balanced codec for one transformed segment.
pub struct CbCodec;

/// Upper bound on the heap bytes held by one Balanced encode of at most `max_transformed` bytes
/// (including its input slice), covering LZP + BWT (`data + src + l_buf + 4n work`, and 2 MB
/// more with `BWT_FORWARD_HELPERS`) and up to four ultra CM entropy bands (`MAX_BANDS = 4`,
/// ~7.2 MiB each).
pub fn encode_reservation(level: i32, max_transformed: usize) -> usize {
    let tables = if level >= 8 { 32 << 20 } else { 4 << 20 };
    let bwt = max_transformed.saturating_mul(7);
    let bands = max_transformed.saturating_mul(6).saturating_add(tables);
    bwt.max(bands).saturating_add(4 << 20)
}

/// Upper bound on the heap bytes held by one Balanced decode of at most `max_transformed` bytes
/// (including its compressed payload), covering `payload + out + l_buf + stage_buf + 4n work`
/// and up to four ultra CM entropy bands.
pub fn decode_reservation(level: i32, max_transformed: usize) -> usize {
    let tables = if level >= 8 { 32 << 20 } else { 4 << 20 };
    let bwt = max_transformed.saturating_mul(8).saturating_add(2 << 20);
    let bands = max_transformed.saturating_mul(4).saturating_add(tables);
    bwt.max(bands).saturating_add(4 << 20)
}

impl crate::traits::Block for CbCodec {
    const TIER: uz_kernels::Tier = uz_kernels::Tier::Balanced;
    const MAX_LEVEL: i32 = 9;
    // QLFC and fast CM use small pair tables. Ultra CM also keeps hashed order-2/3 rows.
    // The LZP table of levels 8-9 (at most 4 MiB) lives before the CM tables are allocated
    // when encoding and after they are freed when decoding, so the 24 MiB term covers it.
    // Entropy bands add one ultra CM state (about 7 MiB) per band past the first, at most one
    // band per MiB of BWT output, and run after the BWT work array is freed: the 16 bytes per
    // input byte cover them (checked by `tests/cb_memory.rs`, at 1 and 16 threads).
    fn fits(plan: &uz_kernels::MemoryPlan, len: usize, level: i32) -> bool {
        crate::traits::linear_fits(plan, len, (if level >= 8 { 24 } else { 4 }) << 20, 16)
    }
    fn encode(data: &[u8], level: i32) -> Vec<u8> {
        encode_segment_block(data, level, &SpareThreads::new(0))
    }
    fn encode_into_mt(data: &[u8], level: i32, _plan: &uz_kernels::MemoryPlan, spare: &SpareThreads, out: &mut Vec<u8>) {
        out.extend_from_slice(&encode_segment_block(data, level, spare));
    }
    fn encode_transformed(
        data: &[u8],
        desc: &uz_kernels::StreamDescriptor,
        level: i32,
        plan: &uz_kernels::MemoryPlan,
        spare: &SpareThreads,
        out: &mut Vec<u8>,
    ) {
        match raw_span(data, desc.repr_id) {
            Some(span) => encode_split_block(data, span, level, spare, out),
            None => Self::encode_into_mt(data, level, plan, spare, out),
        }
    }
    fn decode(data: &[u8], len: usize, level: i32) -> Result<Vec<u8>> {
        decode_segment_block(data, len, level, &SpareThreads::new(0))
    }
    fn decode_mt(data: &[u8], len: usize, level: i32, _plan: &uz_kernels::MemoryPlan, spare: &SpareThreads) -> Result<Vec<u8>> {
        decode_segment_block(data, len, level, spare)
    }
}

/// Codes one bounded segment at `level`, taking threads from `spare` for its BWT and entropy
/// bands. The bytes do not depend on them.
fn encode_segment_block(data: &[u8], level: i32, spare: &SpareThreads) -> Vec<u8> {
    let _clock = stage_clock::start("cb_encode");
    stage_clock::num("n", || data.len());
    let bands = Some(spare);
    if level < 8 {
        return compress_block_impl(data, level, None, false, bands);
    }
    // The LZP pass decides alone: the segment goes through the BWT and the entropy coder once.
    let lzp = lzp_encode_segment(data, SEG_LZP_HASH_BITS, SEG_LZP_MIN_LEN);
    stage_clock::lap("lzp");
    let Some((buf, esc)) = lzp else {
        return compress_block_impl(data, level, None, false, bands);
    };
    let lzp = LzpHeader { esc, hash_bits: SEG_LZP_HASH_BITS, min_len: SEG_LZP_MIN_LEN };
    code_block(data, Some(buf), 0, data.len(), Some(lzp), level, None, bands)
}

/// Bit 7 of the block flags: part of the segment lies raw behind the coded payload, because its
/// transform had entropy-coded it, and the block codes the other bytes only. Bounded segments of any
/// level may have it; UB streams and older segment decoders reject it.
const BLOCK_FLAG_RAW_SPAN: u8 = 0x80;
/// Start of the payload of such a block: offset of the raw part in the segment, then its length (u32 each).
const RAW_SPAN_HEADER: usize = 8;

/// The part of `data` to keep raw: what the transform `repr_id` entropy-coded, if it is large and looks random.
fn raw_span(data: &[u8], repr_id: u8) -> Option<std::ops::Range<usize>> {
    let span = repr::coded_span(repr_id, data)?;
    // The encoder copies the other bytes. At three quarters of the segment or less, that copy and the
    // seven bytes per byte that the BWT holds stay below what `encode_reservation` counts.
    let large = span.len() < data.len() && span.len() >= data.len().div_ceil(4);
    (large && looks_random(&data[span.clone()])).then_some(span)
}

/// Whether the byte values of `p` are spread as evenly as in random data: an order-0 coder would then
/// gain less than 0.1 % on a long `p`.
fn looks_random(p: &[u8]) -> bool {
    let mut count = [0u64; 256];
    for &b in p {
        count[usize::from(b)] += 1;
    }
    let n = p.len() as u64;
    // Random bytes give n * n / 256 + n on average. A segment is below 2^31 bytes: nothing overflows.
    count.iter().map(|c| c * c).sum::<u64>() <= n * n / 256 + n * n / (256 * 256) + 2 * n
}

/// Appends the block of `data` that keeps `span` raw: the 9-byte block header, the
/// [`RAW_SPAN_HEADER`], the payload [`encode_segment_block`] makes of the other bytes, then the span.
/// When those do not shrink, the result is longer than `data` and the caller stores the segment.
fn encode_split_block(data: &[u8], span: std::ops::Range<usize>, level: i32, spare: &SpareThreads, out: &mut Vec<u8>) {
    let mut rest = Vec::with_capacity(data.len() - span.len());
    rest.extend_from_slice(&data[..span.start]);
    rest.extend_from_slice(&data[span.end..]);
    let block = encode_segment_block(&rest, level, spare);
    drop(rest);
    let (header, coded) = block.split_at(9);
    let payload_len = RAW_SPAN_HEADER + coded.len() + span.len();
    out.reserve_exact(9 + payload_len);
    put_u32(out, payload_len as u32);
    put_u32(out, data.len() as u32);
    out.push(header[8] | BLOCK_FLAG_RAW_SPAN);
    put_u32(out, span.start as u32);
    put_u32(out, span.len() as u32);
    out.extend_from_slice(coded);
    out.extend_from_slice(&data[span]);
}

/// Splits the payload of a [`BLOCK_FLAG_RAW_SPAN`] block of a `len`-byte segment into the coded bytes,
/// the offset of the raw part and the raw part. It lies inside the segment and is not all of it.
fn split_raw_span(payload: &[u8], len: usize) -> Result<(&[u8], usize, &[u8])> {
    let bad = || Error::CorruptStream("invalid raw part of a BWT segment".into());
    let (header, body) = payload.split_at_checked(RAW_SPAN_HEADER).ok_or_else(bad)?;
    let (at, raw_len) = (get_u32(header) as usize, get_u32(&header[4..]) as usize);
    if raw_len == 0 || raw_len >= len || at > len - raw_len {
        return Err(bad());
    }
    let coded_len = body.len().checked_sub(raw_len).ok_or_else(bad)?;
    let (coded, raw) = body.split_at(coded_len);
    Ok((coded, at, raw))
}

/// Decodes one bounded segment block, taking threads from `spare` for its entropy bands and
/// inverse BWT.
fn decode_segment_block(data: &[u8], len: usize, level: i32, spare: &SpareThreads) -> Result<Vec<u8>> {
    let flags = if level >= 8 {
        32
    } else if level >= 5 {
        16
    } else {
        8
    };
    // Every level may keep a raw part (0x80), levels 8-9 may add LZP (4) and entropy bands (0x40).
    let extra = BLOCK_FLAG_RAW_SPAN | if level >= 8 { 4 | BLOCK_FLAG_BANDS } else { 0 };
    if data.len() < 9
        || data[8] & !extra != flags
        || get_u32(data) as usize != data.len() - 9
        || get_u32(&data[4..]) as usize != len
    {
        return Err(Error::CorruptStream("invalid BWT segment block".into()));
    }
    let (coded, at, raw) = if data[8] & BLOCK_FLAG_RAW_SPAN != 0 {
        split_raw_span(&data[9..], len)?
    } else {
        (&data[9..], len, &[][..])
    };
    let coded_len = len - raw.len();
    if data[8] & 4 != 0 {
        validate_segment_lzp(coded, coded_len)?;
    }
    let mut out = vec![0; len];
    decompress_block(coded, data[8] & !BLOCK_FLAG_RAW_SPAN, &mut out[..coded_len], None, spare)?;
    // In place, so that a raw part takes no memory `decode_reservation` does not count.
    out.copy_within(at..coded_len, at + raw.len());
    out[at..at + raw.len()].copy_from_slice(raw);
    Ok(out)
}

/// LZP before BWT in bounded segments of levels 8-9: order-4 hash bits and minimum match.
const SEG_LZP_HASH_BITS: i32 = 20;
const SEG_LZP_MIN_LEN: u8 = 128;
/// Largest LZP hash a segment decoder accepts: its table (4 MiB) is what `fits` covers.
const SEG_LZP_HASH_BITS_MAX: u8 = 20;

/// Checks the LZP header of a bounded segment block before anything is allocated:
/// `payload` starts with `bwt_n` (u32), the escape byte, hash bits and minimum match.
fn validate_segment_lzp(payload: &[u8], len: usize) -> Result<()> {
    let Some(h) = payload.get(..7) else {
        return Err(Error::CorruptStream("corrupt lzp header".into()));
    };
    let bwt_n = get_u32(h) as usize;
    let (hash_bits, min_len) = (h[5], h[6]);
    // LZP is only kept when it shortens the segment, and its decoder copies a 4-byte context.
    if bwt_n < 4 || bwt_n >= len {
        return Err(Error::CorruptStream("invalid lzp size".into()));
    }
    if !(12..=SEG_LZP_HASH_BITS_MAX).contains(&hash_bits) || min_len < 16 {
        return Err(Error::CorruptStream("invalid lzp parameters".into()));
    }
    Ok(())
}

#[cfg(test)]
mod lzp_gate_tests;
#[cfg(test)]
mod band_tests;
#[cfg(test)]
mod raw_span_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use qlfc::{mtf_find, mtf_move_to_front, scan_run, Mix4};

    #[test]
    fn mix4_matches_scalar_exact() {
        let mut m = Mix4::default();
        let mut w_ref = [256i32; 4];
        let mut seed = 0x1234_5678u64;
        for step in 0..2000 {
            let mut next_x = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((seed >> 33) as i32) % 4095) - 2047
            };
            let (x0, x1, x2, x3) = (next_x(), next_x(), next_x(), next_x());
            let got = m.mix(x0, x1, x2, x3);
            let sum = w_ref[0] as i64 * x0 as i64
                + w_ref[1] as i64 * x1 as i64
                + w_ref[2] as i64 * x2 as i64
                + w_ref[3] as i64 * x3 as i64;
            let exp = ((sum >> 10) as i32).clamp(-2047, 2047);
            assert_eq!(got, exp, "mix mismatch at step {step}");

            let bit = ((seed >> 20) & 1) as i32;
            let p15 = ((((seed >> 21) as u32) % 32767) + 1).clamp(1, 32767);
            m.upd::<false>(x0, x1, x2, x3, bit, p15, 19);
            let err = (bit << 15) - p15 as i32;
            let half = 1i64 << 18;
            let xs = [x0, x1, x2, x3];
            for k in 0..4 {
                w_ref[k] = w_ref[k].wrapping_add(((err as i64 * xs[k] as i64 + half) >> 19) as i32);
            }
            assert_eq!(m.w, w_ref, "upd mismatch at step {step}");
        }
    }

    #[test]
    fn mtf_helpers_and_scan_run_exact() {
        let mut mtf = [0u8; 256];
        let mut mtf_ref = [0u8; 256];
        for i in 0..256 {
            mtf[i] = i as u8;
            mtf_ref[i] = i as u8;
        }
        for r in [1usize, 2, 3, 7, 14, 15, 16, 17, 31, 32, 33, 127, 255] {
            let target = mtf[r];
            assert_eq!(mtf_find::<false>(&mtf, target), r);
            mtf_move_to_front::<false>(&mut mtf, r, target);
            mtf_ref.copy_within(0..r, 1);
            mtf_ref[0] = target;
            assert_eq!(mtf, mtf_ref);
        }

        let mut buf = [b'A'; 100];
        buf[0] = b'B';
        buf[2] = b'C';
        buf[5] = b'D';
        buf[40] = b'E';
        for start in 0..buf.len() {
            for c in *b"ABCE" {
                // SAFETY: `start < buf.len()` and `end == buf.len()`, so every probed byte is in bounds.
                let got = unsafe { scan_run::<false>(buf.as_ptr(), start, buf.len(), c) };
                let exp = buf[start..].iter().take_while(|&&b| b == c).count() as u32;
                assert_eq!(got, exp, "scan_run mismatch at start={start}, c={c}");
            }
        }
    }

    #[test]
    fn bwt_roundtrip_edge_and_16mib_boundary() {
        for &n in &[0usize, 1, 2, 3, 1023, 1024, 1025, 4096, 65537] {
            let mut data = vec![0u8; n];
            let mut s = 0x9E37_79B9u32;
            for b in &mut data {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = ((s >> 24) as u8) & 31;
            }
            let (l, info) = bwt_forward(&data);
            let mut out = vec![0u8; n];
            assert!(sais::bwt_inverse(&l, &info, &mut out));
            assert_eq!(out, data, "BWT roundtrip failed for n={n}");
        }

        // Exact 16 MiB boundary (`n == 1 << 24`) exercises the 32-bit packed LF `(nxt - 1) << 8` path.
        let n = 1usize << 24;
        let mut data = vec![0u8; n];
        let mut s = 0xCAFE_BABEu32;
        for b in &mut data {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
        let (l, info) = bwt_forward(&data);
        let mut out = vec![0u8; n];
        assert!(sais::bwt_inverse(&l, &info, &mut out));
        assert_eq!(out, data, "BWT roundtrip failed for exact n == 16 MiB");
    }

    #[test]
    fn cb_roundtrip_and_multithread_determinism() {
        let phrase = b"The quick brown fox jumps over the lazy dog while compressing Wikipedia text with Fast-WRT and BWT context mixing. ";
        let mut data = Vec::with_capacity(600_000);
        let mut i = 0u32;
        while data.len() < 600_000 {
            data.extend_from_slice(phrase);
            data.extend_from_slice(format!("section {} alpha beta gamma delta ", i % 97).as_bytes());
            i += 1;
        }
        data.truncate(600_000);
        for level in [1, 4, 5, 8] {
            let c1 = compress(&data, level, 1);
            let c4 = compress(&data, level, 4);
            assert_eq!(c1, c4, "non-deterministic parallel compress at level {level}");
            let d1 = decompress(&c1, 1).expect("decompress 1T failed");
            let d4 = decompress(&c1, 4).expect("decompress 4T failed");
            assert_eq!(d1, data);
            assert_eq!(d4, data);
        }
    }

    #[test]
    fn p0_bwt_run_over_64mb_all_coders() {
        // 70 MB constant slice (> 2^26 = 67,108,864) exercises run exponent e = 26.
        let n = 70_000_000usize;
        let data = vec![b'Z'; n];
        let mut out = vec![0u8; n];

        let mut enc = Vec::new();
        qlfc_encode(&data, &mut enc);
        assert!(qlfc_decode(&enc, &mut out), "qlfc_decode failed on 70 MB run");
        assert!(out.iter().all(|&b| b == b'Z'));

        enc.clear();
        out.fill(0);
        bwt_cm_fast_encode(&data, &mut enc);
        assert!(bwt_cm_fast_decode(&enc, &mut out), "bwt_cm_fast_decode failed on 70 MB run");
        assert!(out.iter().all(|&b| b == b'Z'));

        enc.clear();
        out.fill(0);
        bwt_cm_ultra_encode(&data, &mut enc);
        assert!(
            bwt_cm_ultra_decode(&enc, &mut out),
            "bwt_cm_ultra_decode failed on 70 MB run"
        );
        assert!(out.iter().all(|&b| b == b'Z'));
    }

    #[test]
    fn p0_reject_malicious_headers_and_empty_wrt_word() {
        // 24-byte UB header claiming num_blocks = 0xFFFF_FFFF must be rejected without OOM.
        let mut hdr = vec![0u8; UB_HEADER_SIZE];
        hdr[0] = b'U';
        hdr[1] = b'B';
        hdr[2] = UB_VERSION;
        hdr[3] = 0;
        hdr[20..24].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        assert!(decompress(&hdr, 1).is_err());

        // Fast-WRT stream with an empty dictionary word ("\n") and capitalized reference must fail cleanly.
        let wrt_bad = [1u8, 2, 3, 64, 56, 1, 0, b'\n', 2, 128];
        let mut out = vec![0u8; 16];
        assert!(!fast_wrt_decode(&wrt_bad, &mut out));
    }

    #[test]
    fn reject_legacy_ub_versions_and_verify_v3_levels() {
        let data: Vec<u8> = b"Version rejection and UB v3 roundtrip check across levels 4 and 8. "
            .repeat(500);

        // Verify legacy UB v1 and v2 headers are rejected with Error::Unsupported.
        for ver in [1u8, 2u8] {
            let mut hdr = vec![0u8; UB_HEADER_SIZE];
            hdr[0] = b'U';
            hdr[1] = b'B';
            hdr[2] = ver;
            hdr[3] = 0;
            hdr[4..12].copy_from_slice(&(data.len() as u64).to_le_bytes());
            hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
            assert!(
                matches!(decompress(&hdr, 1), Err(Error::Unsupported(_))),
                "legacy UB v{ver} should be rejected"
            );
        }

        // Verify entropy_mode = 3 (`bwt_cm_strong`, removed) inside a UB v3 archive returns Unsupported.
        let mut blk = vec![0u8; 9 + 5];
        blk[0..4].copy_from_slice(&5u32.to_le_bytes());
        blk[4..8].copy_from_slice(&(data.len() as u32).to_le_bytes());
        blk[8] = 3 << 3; // filter=0, lzp=0, entropy_mode=3
        let mut ub3_ent3 = Vec::with_capacity(UB_HEADER_SIZE + blk.len());
        ub3_ent3.extend_from_slice(&[b'U', b'B', UB_VERSION, 0]);
        put_u64(&mut ub3_ent3, data.len() as u64);
        put_u32(&mut ub3_ent3, crc32(&data));
        put_u32(&mut ub3_ent3, 100 << 20);
        put_u32(&mut ub3_ent3, 1);
        ub3_ent3.extend_from_slice(&blk);
        assert!(matches!(
            decompress(&ub3_ent3, 1),
            Err(Error::Unsupported(_))
        ));

        // Same check with 2 blocks across parallel workers (threads=2): Error::Unsupported must be preserved.
        let mut ub3_par = Vec::with_capacity(UB_HEADER_SIZE + blk.len() * 2);
        ub3_par.extend_from_slice(&[b'U', b'B', UB_VERSION, 0]);
        put_u64(&mut ub3_par, (data.len() * 2) as u64);
        put_u32(&mut ub3_par, 0);
        put_u32(&mut ub3_par, 100 << 20);
        put_u32(&mut ub3_par, 2);
        let mut stored_blk = vec![0u8; 9 + data.len()];
        stored_blk[0..4].copy_from_slice(&(data.len() as u32).to_le_bytes());
        stored_blk[4..8].copy_from_slice(&(data.len() as u32).to_le_bytes());
        stored_blk[8] = 0; // stored
        stored_blk[9..].copy_from_slice(&data);
        ub3_par.extend_from_slice(&stored_blk);
        ub3_par.extend_from_slice(&blk);
        assert!(matches!(
            decompress(&ub3_par, 2),
            Err(Error::Unsupported(_))
        ));

        // Verify both level 4 and level 8 emit UB v3 header and roundtrip.
        let c4 = compress(&data, 4, 1);
        assert_eq!(c4[2], UB_VERSION);
        assert_eq!(decompress(&c4, 1).unwrap(), data);
        let c8 = compress(&data, 8, 1);
        assert_eq!(c8[2], UB_VERSION);
        assert_eq!(decompress(&c8, 1).unwrap(), data);
    }

    #[test]
    fn a_byte_after_the_last_block_is_refused() {
        let dir = std::env::temp_dir().join(format!("ultrazip_cb_trailing_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |file: &str| dir.join(file).to_str().unwrap().to_string();
        let (coded, out) = (path("coded"), path("out"));

        let text = b"an archive ends with its last block. ".repeat(3000);
        let blocks = compress_staged(&text, text.len(), crc32(&text), 0, 1, 1);
        // No block at all: the encoder stores an empty file instead.
        let mut empty = blocks[..UB_HEADER_SIZE].to_vec();
        empty[4..16].fill(0);
        empty[20..].fill(0);
        for (archive, data) in [(blocks, &text[..]), (empty, &[])] {
            assert_eq!(archive[3], 0, "neither stored nor transformed");
            for threads in [1, 2] {
                assert_eq!(decompress(&archive, threads).unwrap(), data);
                std::fs::write(&coded, &archive).unwrap();
                decompress_file_streaming(&coded, &out, threads).unwrap().unwrap();
                assert_eq!(std::fs::read(&out).unwrap(), data);

                let longer = [&archive[..], &[0]].concat();
                std::fs::write(&coded, &longer).unwrap();
                for refused in [
                    decompress(&longer, threads).map(|_| ()),
                    decompress_file_streaming(&coded, &out, threads).map(|_| ()),
                ] {
                    assert!(
                        matches!(&refused, Err(Error::CorruptStream(text)) if text.contains("trailing")),
                        "{} bytes, {threads} threads: {refused:?}",
                        data.len()
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_worker_that_panics_ends_the_file_pipelines() {
        // Two workers keep two blocks in flight: with five, the main thread waits for room.
        let bs = level_block_size(1) as usize;
        let mut data = Vec::with_capacity(5 * bs);
        for i in 0u32.. {
            data.extend_from_slice(format!("record {i} of the pipeline test, {} ", i % 97).as_bytes());
            if data.len() >= 5 * bs {
                break;
            }
        }
        data.truncate(5 * bs);
        let archive = compress_staged(&data, data.len(), crc32(&data), 0, 1, 4);
        assert_eq!(archive[3], 0, "neither stored nor transformed");
        crate::pipeline_tests::Pipelines {
            name: "cb",
            compress: compress_file_streaming,
            decompress: decompress_file_streaming,
        }
        .check(2, (&data, 5), (&archive, 5), |arc| {
            // The first block claims a stripe count that no encoder writes.
            let (header, flags) = (UB_HEADER_SIZE + 9, arc[UB_HEADER_SIZE + 8]);
            let sizes = if flags & 3 == 2 { 4 } else { 0 } + if flags & 4 != 0 { 7 } else { 0 };
            arc[header + sizes + 4] = 9;
        });
    }

    #[test]
    fn streaming_file_io_parity_1t_and_4t() {
        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let in_p = tmp.join(format!("uz_cb_stream_in_{pid}.bin"));
        let ub1_p = tmp.join(format!("uz_cb_stream_1t_{pid}.ub"));
        let ub4_p = tmp.join(format!("uz_cb_stream_4t_{pid}.ub"));
        let dec1_p = tmp.join(format!("uz_cb_stream_d1_{pid}.bin"));
        let dec4_p = tmp.join(format!("uz_cb_stream_d4_{pid}.bin"));
        let repr_p = tmp.join(format!("uz_cb_stream_repr_{pid}.ub"));

        // > 4.5 MB multi-block input at level 1 (2 MiB block size -> 3 blocks)
        let phrase = b"Streaming UB file I/O test block with text and numbers 0123456789 alpha beta gamma! ";
        let mut data = Vec::with_capacity(4_600_000);
        let mut idx = 0u32;
        while data.len() < 4_600_000 {
            data.extend_from_slice(phrase);
            data.extend_from_slice(format!("rec={idx} ").as_bytes());
            idx += 1;
        }
        data.truncate(4_600_000);
        std::fs::write(&in_p, &data).unwrap();

        let in_s = in_p.to_str().unwrap();
        let ub1_s = ub1_p.to_str().unwrap();
        let ub4_s = ub4_p.to_str().unwrap();
        let dec1_s = dec1_p.to_str().unwrap();
        let dec4_s = dec4_p.to_str().unwrap();
        let repr_s = repr_p.to_str().unwrap();

        let (ci1, co1) = compress_file_streaming(in_s, ub1_s, 1, 1).expect("stream c 1T");
        let (ci4, co4) = compress_file_streaming(in_s, ub4_s, 1, 4).expect("stream c 4T");
        assert_eq!(ci1, data.len() as u64);
        assert_eq!(ci4, data.len() as u64);
        assert_eq!(co1, co4);

        let b1 = std::fs::read(&ub1_p).unwrap();
        let b4 = std::fs::read(&ub4_p).unwrap();
        assert_eq!(b1, b4, "streaming 1T vs 4T non-deterministic");
        assert_eq!(decompress(&b1, 2).expect("mem decode of stream ub"), data);

        let (di1, do1) = decompress_file_streaming(ub1_s, dec1_s, 1)
            .expect("stream d 1T")
            .expect("expected Some for repr_id==0");
        let (di4, do4) = decompress_file_streaming(ub1_s, dec4_s, 4)
            .expect("stream d 4T")
            .expect("expected Some for repr_id==0");
        assert_eq!((di1, do1), (co1, data.len() as u64));
        assert_eq!((di4, do4), (co1, data.len() as u64));
        assert_eq!(std::fs::read(&dec1_p).unwrap(), data);
        assert_eq!(std::fs::read(&dec4_p).unwrap(), data);

        // repr_id != 0 must return Ok(None) cleanly
        let mut repr_hdr = vec![0u8; UB_HEADER_SIZE];
        repr_hdr[0] = b'U';
        repr_hdr[1] = b'B';
        repr_hdr[2] = UB_VERSION;
        repr_hdr[3] = 2 << 1; // repr_id = 2
        std::fs::write(&repr_p, &repr_hdr).unwrap();
        assert_eq!(
            decompress_file_streaming(repr_s, dec1_s, 1).expect("repr check"),
            None
        );

        // Empty file streaming roundtrip
        std::fs::write(&in_p, b"").unwrap();
        let (ei, eo) = compress_file_streaming(in_s, ub1_s, 1, 2).expect("empty stream c");
        assert_eq!((ei, eo), (0, UB_HEADER_SIZE as u64));
        let (edi, edo) = decompress_file_streaming(ub1_s, dec1_s, 2)
            .expect("empty stream d")
            .expect("expected Some");
        assert_eq!((edi, edo), (UB_HEADER_SIZE as u64, 0));
        assert!(std::fs::read(&dec1_p).unwrap().is_empty());

        for f in [&in_p, &ub1_p, &ub4_p, &dec1_p, &dec4_p, &repr_p] {
            let _ = std::fs::remove_file(f);
        }
    }
}
