// Public API for ultrazip fast context mixing codec ("UC" magic).
// Deterministic across thread counts: block boundaries depend only on level.
mod common;
mod model;
mod prep;

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use uz_kernels::{Error, Result};
use uz_transforms::repr;
use uz_kernels::crc32::{crc32, crc32_update};
use common::{AlignedBuf, Decoder, Encoder};
use model::{decode_level, encode_level_mt, level_cfg};
use prep::{detect_prep, exe_decode_inplace, exe_encode, wrt_decode, wrt_encode, PrepKind};

const FORMAT_VER: u8 = 5;
const HEADER_SIZE: usize = 24;

/// Bit 7 of a coded block's first byte (whose low bits hold the [`PrepKind`]): the block was
/// coded with the adaptive simplex final blend instead of the fixed `(1/8, 3/8, 4/8)` one.
/// Encoders set it at levels 3..=9 and never below; blocks without it decode with the legacy
/// blend, so older archives keep decoding unchanged, and older decoders reject flagged blocks.
const FLAG_QP_MIXER: u8 = 0x80;

/// Whether the encoder of `level` uses the adaptive final blend (`FLAG_QP_MIXER`).
fn qp_level(level: i32) -> bool {
    level.clamp(1, 9) >= 3
}

#[cold]
fn io_err(ctx: impl std::fmt::Display, e: std::io::Error) -> Error {
    Error::Io(std::io::Error::new(e.kind(), format!("{ctx}: {e}")))
}

/// Locks a pipeline mutex, tolerating poisoning: `crate::EndOnPanic` ends the other threads
/// and `std::thread::scope` re-raises the panic, so a poisoned state never yields an `Ok`
/// result.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Condvar::wait` with the same poisoning policy as [`lock`].
fn wait<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(g).unwrap_or_else(PoisonError::into_inner)
}

/// Little-endian `u32` at `b[off..off + 4]`, or `None` if truncated.
fn le_u32(b: &[u8], off: usize) -> Option<u32> {
    b.get(off..)?.first_chunk().map(|c| u32::from_le_bytes(*c))
}

/// Little-endian `u64` at `b[off..off + 8]`, or `None` if truncated.
fn le_u64(b: &[u8], off: usize) -> Option<u64> {
    b.get(off..)?.first_chunk().map(|c| u64::from_le_bytes(*c))
}

/// Fixed 24-byte UC header fields after the magic/version/level byte.
struct HeaderFields {
    orig_size: u64,
    crc: u32,
    block_size: u64,
    num_blocks: u64,
}

fn try_alloc_zeroed(len: usize, msg: &'static str) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::CorruptStream(msg.into()))?;
    v.resize(len, 0);
    Ok(v)
}

fn parse_header_fields(hdr: &[u8]) -> Result<HeaderFields> {
    let short = || Error::CorruptStream("truncated UC header".into());
    Ok(HeaderFields {
        orig_size: le_u64(hdr, 4).ok_or_else(short)?,
        crc: le_u32(hdr, 12).ok_or_else(short)?,
        block_size: le_u32(hdr, 16).ok_or_else(short)? as u64,
        num_blocks: le_u32(hdr, 20).ok_or_else(short)? as u64,
    })
}

fn compress_block(p: &[u8], level: i32) -> Vec<u8> {
    compress_block_impl(p, level, true, qp_level(level))
}

/// `qp` selects the adaptive final blend (`FLAG_QP_MIXER`); it must be `false` at levels 1..=2,
/// where decoders reject the flag.
fn compress_block_impl(p: &[u8], level: i32, preprocess: bool, qp: bool) -> Vec<u8> {
    compress_block_impl_mt(p, level, preprocess, qp, None)
}

fn compress_block_impl_mt(
    p: &[u8],
    level: i32,
    preprocess: bool,
    qp: bool,
    spare: Option<&uz_kernels::SpareThreads>,
) -> Vec<u8> {
    let n = p.len();
    if n == 0 {
        return Vec::new();
    }

    let mut prep = if preprocess { detect_prep(p) } else { PrepKind::None };
    let staged: Option<Vec<u8>> = match prep {
        PrepKind::Wrt => {
            if let Some(s) = wrt_encode(
                p,
                level >= 5,
                if level >= 7 { 2048 } else { 1024 },
                if level >= 7 { 64 } else { 32 },
            ) {
                Some(s)
            } else {
                prep = PrepKind::None;
                None
            }
        }
        PrepKind::Exe => Some(exe_encode(p)),
        PrepKind::None => None,
    };

    let src: &[u8] = staged.as_deref().unwrap_or(p);
    let src_n = src.len();
    let blk_hdr = if prep == PrepKind::Wrt { 5 } else { 1 };
    let cap = src_n + 64;
    // SAFETY: `Encoder` writes sequentially into `0..enc_sz`, and we only read `0..enc_sz`.
    let mut coded = unsafe { AlignedBuf::alloc_uninit(cap) };
    // SAFETY: `coded` owns `cap` writable bytes, outlives `enc`, and is not otherwise accessed
    // until `enc` is done.
    let mut enc = unsafe { Encoder::new(coded.as_mut_ptr(), cap) };
    encode_level_mt(level, src, &mut enc, qp, spare);
    // Free preprocessed buffer immediately before allocating/copying compressed output.
    drop(staged);

    let enc_sz = enc.size();
    let total = blk_hdr + enc_sz;

    if enc.overflow || total >= n {
        drop(coded);
        p.to_vec()
    } else {
        let mut out = Vec::with_capacity(total);
        out.push(prep as u8 | if qp { FLAG_QP_MIXER } else { 0 });
        if prep == PrepKind::Wrt {
            out.extend_from_slice(&(src_n as u32).to_le_bytes());
        }
        // SAFETY: `Encoder` initialized bytes `0..enc_sz` and `enc_sz <= cap`.
        out.extend_from_slice(unsafe { coded.as_slice_prefix(enc_sz) });
        out
    }
}

fn decompress_block(comp: &[u8], dst: &mut [u8], level: i32) -> bool {
    let orig_n = dst.len();
    if orig_n == 0 {
        return comp.is_empty();
    }
    if comp.len() == orig_n {
        dst.copy_from_slice(comp);
        return true;
    }
    if comp.len() < 2 {
        return false;
    }
    // A stored block (above) is as long as its input and a coded one is shorter, so the flag
    // is only ever read from a coded block's first byte.
    let use_qp = comp[0] & FLAG_QP_MIXER != 0;
    if use_qp && !qp_level(level) {
        return false;
    }
    let Some(prep) = PrepKind::from_u8(comp[0] & !FLAG_QP_MIXER) else {
        return false;
    };
    match prep {
        PrepKind::None | PrepKind::Exe => {
            let mut dec = Decoder::new(&comp[1..]);
            decode_level(level, dst, &mut dec, use_qp);
            if prep == PrepKind::Exe {
                exe_decode_inplace(dst);
            }
            true
        }
        PrepKind::Wrt => {
            if comp.len() < 6 {
                return false;
            }
            let staged_n = u32::from_le_bytes([comp[1], comp[2], comp[3], comp[4]]) as usize;
            if staged_n == 0 || staged_n > orig_n {
                return false;
            }
            let mut staged = vec![0u8; staged_n];
            let mut dec = Decoder::new(&comp[5..]);
            decode_level(level, &mut staged, &mut dec, use_qp);
            wrt_decode(&staged, dst)
        }
    }
}

pub fn compress(data: &[u8], level: i32, threads: usize) -> Vec<u8> {
    let n = data.len();
    let crc = crc32(data);
    let repr = repr::auto_repr_encode_opt(data, repr::CODEC_FCM, level);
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
        repr::auto_repr_encode_owned(data, repr::CODEC_FCM, level, threads);
    compress_staged(&src_vec, n, crc, repr_id, level, threads)
}

fn bounded_workers(threads: usize, num_blocks: usize, hash_mb: usize) -> usize {
    let threads = crate::worker_count(threads);
    if threads <= 1 || num_blocks <= 1 {
        return 1;
    }
    // Bound concurrent workers on large-hash levels (L7-L9) to stay RAM-safe on 16T+ CPUs
    // while preserving explicit 1T-6T/8T parallelism and exact cross-thread determinism.
    let ram_cap = if hash_mb >= 384 {
        4
    } else if hash_mb >= 256 {
        6
    } else if hash_mb >= 192 {
        8
    } else {
        usize::MAX
    };
    threads.min(num_blocks).min(ram_cap)
}

fn compress_staged(src: &[u8], n: usize, crc: u32, repr_id: u8, level: i32, threads: usize) -> Vec<u8> {
    let level = level.clamp(1, 9);
    let threads = crate::worker_count(threads);
    let sn = src.len();

    let cfg = level_cfg(level);
    let block_size = (cfg.block_mb as usize) << 20;
    let num_blocks = if sn == 0 { 0 } else { sn.div_ceil(block_size) };
    assert!(
        num_blocks <= u32::MAX as usize,
        "UC archive exceeds u32::MAX blocks"
    );
    let repr_extra = if repr_id != 0 { 8 } else { 0 };
    let table_off = HEADER_SIZE + repr_extra;

    let write_header = |out: &mut Vec<u8>| {
        out.push(b'U');
        out.push(b'C');
        out.push(FORMAT_VER);
        out.push(((level as u8) & 0x0F) | ((repr_id & 0x0F) << 4));
        out.extend_from_slice(&(n as u64).to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(block_size as u32).to_le_bytes());
        out.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        if repr_id != 0 {
            out.extend_from_slice(&(sn as u64).to_le_bytes());
        }
        out.resize(table_off + num_blocks * 4, 0);
    };

    if num_blocks <= 1 {
        let blk = if num_blocks == 1 {
            compress_block(&src[..sn], level)
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(table_off + num_blocks * 4 + blk.len());
        write_header(&mut out);
        if num_blocks == 1 {
            out[table_off..table_off + 4].copy_from_slice(&(blk.len() as u32).to_le_bytes());
            out.extend_from_slice(&blk);
        }
        return out;
    }

    let mut out = Vec::with_capacity(table_off + num_blocks * 4 + (sn / 4));
    write_header(&mut out);

    let nw = bounded_workers(threads, num_blocks, cfg.hash_mb);
    if nw <= 1 {
        for b in 0..num_blocks {
            let off = b * block_size;
            let end = (off + block_size).min(sn);
            let blk = compress_block(&src[off..end], level);
            let p = table_off + b * 4;
            out[p..p + 4].copy_from_slice(&(blk.len() as u32).to_le_bytes());
            out.extend_from_slice(&blk);
            drop(blk);
        }
        out
    } else {
        struct OutState {
            out: Vec<u8>,
            ready: Vec<Option<Vec<u8>>>,
            next_write: usize,
        }
        let next_blk = AtomicUsize::new(0);
        let state = std::sync::Mutex::new(OutState {
            out,
            ready: vec![None; num_blocks],
            next_write: 0,
        });
        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let b = next_blk.fetch_add(1, Ordering::Relaxed);
                    if b >= num_blocks {
                        break;
                    }
                    let off = b * block_size;
                    let end = (off + block_size).min(sn);
                    let blk = compress_block(&src[off..end], level);
                    let mut st = lock(&state);
                    st.ready[b] = Some(blk);
                    while st.next_write < num_blocks {
                        let idx = st.next_write;
                        let Some(done_blk) = st.ready[idx].take() else {
                            break;
                        };
                        let p = table_off + idx * 4;
                        st.out[p..p + 4].copy_from_slice(&(done_blk.len() as u32).to_le_bytes());
                        st.out.extend_from_slice(&done_blk);
                        drop(done_blk);
                        st.next_write = idx + 1;
                    }
                });
            }
        });
        state.into_inner().unwrap_or_else(PoisonError::into_inner).out
    }
}

/// What the ceiling errors call the archive.
const UC_ARCHIVE: &str = "this UC archive";

/// Most heap one worker holds inside [`decompress_block`], for blocks of `raw` bytes at
/// most: the model and the text a word transform decodes from.
fn block_work_bytes(level: i32, raw: usize) -> usize {
    model_bytes(level).saturating_add(raw).saturating_add(SMALL_BYTES)
}

/// [`decompress_with_limit`] without a ceiling.
pub fn decompress(data: &[u8], threads: usize) -> Result<Vec<u8>> {
    decompress_with_limit(data, threads, usize::MAX)
}

/// Decodes a UC archive on `threads` workers, or on fewer when that is what keeps the heap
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
    if n < HEADER_SIZE || data[0] != b'U' || data[1] != b'C' {
        return Err(Error::CorruptStream("not a UC fast-cm file".into()));
    }
    let ver = data[2];
    if ver != FORMAT_VER {
        return Err(Error::Unsupported("unsupported UC format version".into()));
    }
    let level = (data[3] & 0x0F) as i32;
    let repr_id = (data[3] >> 4) & 0x0F;
    if !(1..=9).contains(&level) {
        return Err(Error::CorruptStream("corrupt UC header (level)".into()));
    }
    let HeaderFields {
        orig_size,
        crc,
        block_size: block_size_u64,
        num_blocks: num_blocks_u64,
    } = parse_header_fields(data)?;

    if orig_size > isize::MAX as u64 {
        return Err(Error::CorruptStream("corrupt UC header (size)".into()));
    }
    if orig_size == 0 {
        return if n != HEADER_SIZE {
            Err(Error::CorruptStream("UC trailing bytes".into()))
        } else if crc32(&[]) == crc {
            Ok(Vec::new())
        } else {
            Err(Error::CorruptStream("CRC mismatch".into()))
        };
    }
    if block_size_u64 == 0 {
        return Err(Error::CorruptStream("corrupt UC header (block_size)".into()));
    }
    let block_size = usize::try_from(block_size_u64)
        .map_err(|_| Error::CorruptStream("corrupt UC header (block_size)".into()))?;
    let num_blocks = usize::try_from(num_blocks_u64)
        .map_err(|_| Error::CorruptStream("corrupt UC header (num_blocks)".into()))?;

    let mut hdr_end = HEADER_SIZE;
    let staged_size_u64 = if repr_id != 0 {
        if n < HEADER_SIZE + 8 {
            return Err(Error::CorruptStream("truncated UC repr header".into()));
        }
        let ss = le_u64(data, HEADER_SIZE)
            .ok_or_else(|| Error::CorruptStream("truncated UC repr header".into()))?;
        hdr_end += 8;
        if ss > isize::MAX as u64 {
            return Err(Error::CorruptStream("corrupt UC staged size".into()));
        }
        ss
    } else {
        orig_size
    };
    let staged_size = usize::try_from(staged_size_u64)
        .map_err(|_| Error::CorruptStream("corrupt UC staged size".into()))?;
    let expected_blocks = if staged_size_u64 == 0 {
        0u64
    } else {
        staged_size_u64.div_ceil(block_size_u64)
    };
    if num_blocks_u64 != expected_blocks {
        return Err(Error::CorruptStream("corrupt UC header (num_blocks)".into()));
    }

    let table_bytes = num_blocks
        .checked_mul(4)
        .ok_or_else(|| Error::CorruptStream("corrupt UC header (num_blocks)".into()))?;
    let table_end = hdr_end
        .checked_add(table_bytes)
        .ok_or_else(|| Error::CorruptStream("corrupt UC header (num_blocks)".into()))?;
    if n < table_end {
        return Err(Error::CorruptStream("truncated UC header".into()));
    }

    let need = |workers: usize| {
        let decode = block_work_bytes(level, block_size.min(staged_size)).saturating_mul(workers);
        // Undoing the transform holds its input and its output, once the workers are gone.
        let undo = if repr_id != 0 { orig_size as usize } else { 0 };
        // The archive and its output, and two `usize` per block below.
        n.saturating_add(num_blocks.saturating_mul(2 * size_of::<usize>()))
            .saturating_add(staged_size)
            .saturating_add(decode.max(undo))
    };
    let nw = bounded_workers(threads, num_blocks, level_cfg(level).hash_mb);
    let nw = crate::workers_within(UC_ARCHIVE, nw, max_mem_bytes, need)?;

    let mut blens = Vec::with_capacity(num_blocks);
    let mut boffs = Vec::with_capacity(num_blocks);
    let mut off_in = table_end;
    for b in 0..num_blocks {
        let len = le_u32(data, hdr_end + b * 4)
            .ok_or_else(|| Error::CorruptStream("truncated UC header".into()))?
            as usize;
        if len > n - off_in {
            return Err(Error::CorruptStream("truncated UC block data".into()));
        }
        let expected_raw = (staged_size - b * block_size).min(block_size);
        if expected_raw > 0 && len != expected_raw && len < 2 {
            return Err(Error::CorruptStream("corrupt UC block".into()));
        }
        blens.push(len);
        boffs.push(off_in);
        off_in += len;
    }
    if off_in != n {
        return Err(Error::CorruptStream("UC trailing bytes".into()));
    }

    let mut out = try_alloc_zeroed(staged_size, "UC output allocation failed")?;

    if nw <= 1 {
        for b in 0..num_blocks {
            let off = b * block_size;
            let end = (off + block_size).min(staged_size);
            if !decompress_block(
                &data[boffs[b]..boffs[b] + blens[b]],
                &mut out[off..end],
                level,
            ) {
                return Err(Error::CorruptStream("corrupt UC block".into()));
            }
        }
    } else {
        let ok_all = AtomicBool::new(true);
        // Hand out disjoint `&mut` block slices in block order (same schedule as the former
        // atomic counter); one uncontended lock per multi-MB block is negligible.
        let jobs = Mutex::new(out.chunks_mut(block_size).zip(boffs.iter().zip(&blens)));

        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| {
                    while ok_all.load(Ordering::Relaxed) {
                        let Some((dst, (&off, &len))) = lock(&jobs).next() else {
                            break;
                        };
                        if !decompress_block(&data[off..off + len], dst, level) {
                            ok_all.store(false, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        if !ok_all.load(Ordering::Relaxed) {
            return Err(Error::CorruptStream("corrupt UC block".into()));
        }
    }

    let out = if repr_id != 0 {
        let dec = repr::auto_repr_decode_bounded(repr_id, out, orig_size as usize)?;
        if dec.len() as u64 != orig_size {
            return Err(Error::CorruptStream("UC repr size mismatch".into()));
        }
        dec
    } else {
        out
    };
    if crc32(&out) != crc {
        return Err(Error::CorruptStream("CRC mismatch: corrupt UC input".into()));
    }
    Ok(out)
}

const STREAM_IO_BUF: usize = 1 << 20;

fn read_chunk(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut got = 0usize;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// Streams `in_path` into a wire-compatible UC archive (`repr_id == 0`) at `out_path`
/// using bounded `nw + 2` in-flight blocks and incremental CRC-32.
/// Returns `(orig_bytes, archive_bytes)`.
pub fn compress_file_streaming(
    in_path: &str,
    out_path: &str,
    level: i32,
    threads: usize,
) -> Result<(u64, u64)> {
    let level = level.clamp(1, 9);
    let threads = crate::worker_count(threads);
    let cfg = level_cfg(level);
    let block_size = (cfg.block_mb as usize) << 20;

    let in_file = File::open(in_path).map_err(|e| io_err(format_args!("open {in_path}"), e))?;
    let orig_size = in_file
        .metadata()
        .map_err(|e| io_err(format_args!("stat {in_path}"), e))?
        .len();
    let num_blocks_u64 = if orig_size == 0 {
        0u64
    } else {
        orig_size.div_ceil(block_size as u64)
    };
    if num_blocks_u64 > u32::MAX as u64 {
        return Err(Error::InvalidInput("UC archive exceeds u32::MAX blocks".into()));
    }
    let num_blocks = usize::try_from(num_blocks_u64)
        .map_err(|_| Error::InvalidInput("UC archive exceeds platform block limit".into()))?;
    let table_bytes = num_blocks
        .checked_mul(4)
        .ok_or_else(|| Error::InvalidInput("UC block table overflow".into()))?;

    let out_file =
        File::create(out_path).map_err(|e| io_err(format_args!("create {out_path}"), e))?;
    let mut writer = BufWriter::with_capacity(STREAM_IO_BUF, out_file);

    let write_hdr = |buf: &mut Vec<u8>, crc: u32| {
        buf.clear();
        buf.push(b'U');
        buf.push(b'C');
        buf.push(FORMAT_VER);
        buf.push((level as u8) & 0x0F); // repr_id == 0
        buf.extend_from_slice(&orig_size.to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&(block_size as u32).to_le_bytes());
        buf.extend_from_slice(&(num_blocks as u32).to_le_bytes());
    };

    if num_blocks == 0 {
        let mut hdr = Vec::with_capacity(HEADER_SIZE);
        write_hdr(&mut hdr, crc32(&[]));
        writer
            .write_all(&hdr)
            .map_err(|e| io_err(format_args!("write {out_path}"), e))?;
        writer
            .flush()
            .map_err(|e| io_err(format_args!("flush {out_path}"), e))?;
        return Ok((0, HEADER_SIZE as u64));
    }

    // Write 24B placeholder header + `num_blocks * 4` zeroed length table.
    let mut hdr_and_table = vec![0u8; HEADER_SIZE + table_bytes];
    writer
        .write_all(&hdr_and_table)
        .map_err(|e| io_err(format_args!("write {out_path}"), e))?;

    let mut blens = vec![0u32; num_blocks];
    let mut out_bytes = (HEADER_SIZE + table_bytes) as u64;
    let nw = bounded_workers(threads, num_blocks, cfg.hash_mb);
    let final_crc = if nw <= 1 {
        let mut reader = BufReader::with_capacity(STREAM_IO_BUF, in_file);
        let mut raw = vec![0u8; block_size];
        let mut crc = 0u32;
        let mut rem = orig_size;
        for slot in &mut blens {
            let want = (rem.min(block_size as u64)) as usize;
            let got = read_chunk(&mut reader, &mut raw[..want])
                .map_err(|e| io_err(format_args!("read {in_path}"), e))?;
            if got != want {
                return Err(Error::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("unexpected EOF reading {in_path}"),
                )));
            }
            crc = crc32_update(crc, &raw[..want]);
            let blk = compress_block(&raw[..want], level);
            let blen = u32::try_from(blk.len())
                .map_err(|_| Error::InvalidInput("compressed UC block exceeds u32::MAX".into()))?;
            *slot = blen;
            writer
                .write_all(&blk)
                .map_err(|e| io_err(format_args!("write {out_path}"), e))?;
            out_bytes += blen as u64;
            rem -= want as u64;
        }
        crc
    } else {
        struct PipeState {
            in_q: VecDeque<(usize, Vec<u8>)>,
            ready: BTreeMap<usize, Vec<u8>>,
            next_write: usize,
            reader_done: bool,
            err: Option<Error>,
            crc: u32,
        }
        let max_inflight = nw + 2;
        let pipe = Mutex::new(PipeState {
            in_q: VecDeque::with_capacity(max_inflight),
            ready: BTreeMap::new(),
            next_write: 0,
            reader_done: false,
            err: None,
            crc: 0,
        });
        let cv_space = Condvar::new();
        let cv_work = Condvar::new();
        let cv_out = Condvar::new();
        let stop = || {
            lock(&pipe).err = Some(Error::Io(io::Error::other("a UC encoder thread panicked")));
            cv_space.notify_all();
            cv_work.notify_all();
            cv_out.notify_all();
        };

        std::thread::scope(|s| {
            let _end = crate::EndOnPanic(&stop);
            // Reader thread: reads blocks under bounded `nw + 2` in-flight cap and updates CRC.
            s.spawn(|| {
                let _end = crate::EndOnPanic(&stop);
                let mut reader = BufReader::with_capacity(STREAM_IO_BUF, in_file);
                let mut rem = orig_size;
                let mut crc = 0u32;
                for b in 0..num_blocks {
                    {
                        let mut st = lock(&pipe);
                        while st.err.is_none() && b.saturating_sub(st.next_write) >= max_inflight {
                            st = wait(&cv_space, st);
                        }
                        if st.err.is_some() {
                            break;
                        }
                    }
                    let want = (rem.min(block_size as u64)) as usize;
                    let mut raw = vec![0u8; want];
                    match read_chunk(&mut reader, &mut raw) {
                        Ok(got) if got == want => {
                            crc = crc32_update(crc, &raw);
                            rem -= want as u64;
                            let mut st = lock(&pipe);
                            if st.err.is_some() {
                                break;
                            }
                            st.in_q.push_back((b, raw));
                            cv_work.notify_one();
                        }
                        Ok(_) => {
                            let mut st = lock(&pipe);
                            if st.err.is_none() {
                                st.err = Some(Error::Io(io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    format!("unexpected EOF reading {in_path}"),
                                )));
                            }
                            break;
                        }
                        Err(e) => {
                            let mut st = lock(&pipe);
                            if st.err.is_none() {
                                st.err = Some(io_err(format_args!("read {in_path}"), e));
                            }
                            break;
                        }
                    }
                }
                let mut st = lock(&pipe);
                st.crc = crc;
                st.reader_done = true;
                cv_work.notify_all();
                cv_out.notify_all();
            });

            // Compression workers.
            for _ in 0..nw {
                s.spawn(|| loop {
                    let _end = crate::EndOnPanic(&stop);
                    let job = {
                        let mut st = lock(&pipe);
                        loop {
                            if st.err.is_some() {
                                return;
                            }
                            if let Some(j) = st.in_q.pop_front() {
                                break Some(j);
                            }
                            if st.reader_done {
                                break None;
                            }
                            st = wait(&cv_work, st);
                        }
                    };
                    let Some((b, raw)) = job else {
                        break;
                    };
                    #[cfg(test)]
                    crate::pipeline_tests::hit(in_path, b);
                    let blk = compress_block(&raw, level);
                    drop(raw);
                    let mut st = lock(&pipe);
                    if st.err.is_some() {
                        break;
                    }
                    st.ready.insert(b, blk);
                    if b == st.next_write {
                        cv_out.notify_one();
                    }
                });
            }

            // Main thread writes compressed blocks strictly in block order `0..num_blocks`.
            for (b, blen_slot) in blens.iter_mut().enumerate() {
                let blk: std::result::Result<Vec<u8>, ()> = {
                    let mut st = lock(&pipe);
                    loop {
                        if let Some(done) = st.ready.remove(&b) {
                            break Ok(done);
                        }
                        if st.err.is_some() {
                            break Err(());
                        }
                        st = wait(&cv_out, st);
                    }
                };
                match blk {
                    Ok(done) => {
                        let blen = match u32::try_from(done.len()) {
                            Ok(v) => v,
                            Err(_) => {
                                let mut st = lock(&pipe);
                                st.err = Some(Error::InvalidInput(
                                    "compressed UC block exceeds u32::MAX".into(),
                                ));
                                cv_space.notify_all();
                                cv_work.notify_all();
                                break;
                            }
                        };
                        if let Err(e) = writer.write_all(&done) {
                            let mut st = lock(&pipe);
                            st.err = Some(io_err(format_args!("write {out_path}"), e));
                            cv_space.notify_all();
                            cv_work.notify_all();
                            break;
                        }
                        drop(done);
                        *blen_slot = blen;
                        out_bytes += blen as u64;
                        let mut st = lock(&pipe);
                        st.next_write = b + 1;
                        cv_space.notify_one();
                    }
                    Err(()) => break,
                }
            }
        });

        let st = pipe.into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = st.err {
            return Err(e);
        }
        st.crc
    };

    writer
        .flush()
        .map_err(|e| io_err(format_args!("flush {out_path}"), e))?;
    let mut out_file = writer
        .into_inner()
        .map_err(|e| io_err(format_args!("flush {out_path}"), e.into_error()))?;
    out_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| io_err(format_args!("seek {out_path}"), e))?;
    write_hdr(&mut hdr_and_table, final_crc);
    for &blen in &blens {
        hdr_and_table.extend_from_slice(&blen.to_le_bytes());
    }
    out_file
        .write_all(&hdr_and_table)
        .map_err(|e| io_err(format_args!("patch header {out_path}"), e))?;
    out_file
        .flush()
        .map_err(|e| io_err(format_args!("flush {out_path}"), e))?;
    Ok((orig_size, out_bytes))
}

/// [`decompress_file_streaming_with_limit`] without a ceiling.
pub fn decompress_file_streaming(
    in_path: &str,
    out_path: &str,
    threads: usize,
) -> Result<Option<(u64, u64)>> {
    decompress_file_streaming_with_limit(in_path, out_path, threads, usize::MAX)
}

/// Streams a `repr_id == 0` UC archive from `in_path` to `out_path` with bounded `nw + 2`
/// in-flight blocks and incremental CRC-32 verification.
/// Returns `Ok(None)` when `repr_id != 0` so callers can fall back to in-memory decoding.
///
/// It takes fewer workers than `threads` when that is what keeps its heap within
/// `max_mem_bytes`. The block table is read and checked before `out_path` is created.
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
    let mut in_file = File::open(in_path).map_err(|e| io_err(format_args!("open {in_path}"), e))?;
    let in_len = in_file
        .metadata()
        .map_err(|e| io_err(format_args!("stat {in_path}"), e))?
        .len();
    if in_len < HEADER_SIZE as u64 {
        return Err(Error::CorruptStream("not a UC fast-cm file".into()));
    }
    let mut hdr = [0u8; HEADER_SIZE];
    in_file
        .read_exact(&mut hdr)
        .map_err(|e| io_err(format_args!("read {in_path}"), e))?;
    if hdr[0] != b'U' || hdr[1] != b'C' {
        return Err(Error::CorruptStream("not a UC fast-cm file".into()));
    }
    let ver = hdr[2];
    if ver != FORMAT_VER {
        return Err(Error::Unsupported("unsupported UC format version".into()));
    }
    let level = (hdr[3] & 0x0F) as i32;
    let repr_id = (hdr[3] >> 4) & 0x0F;
    if !(1..=9).contains(&level) {
        return Err(Error::CorruptStream("corrupt UC header (level)".into()));
    }
    if repr_id != 0 {
        return Ok(None);
    }

    let HeaderFields {
        orig_size,
        crc,
        block_size: block_size_u64,
        num_blocks: num_blocks_u64,
    } = parse_header_fields(&hdr)?;

    if orig_size == 0 {
        if in_len != HEADER_SIZE as u64 {
            return Err(Error::CorruptStream("UC trailing bytes".into()));
        }
        if crc32(&[]) != crc {
            return Err(Error::CorruptStream("CRC mismatch".into()));
        }
        create()?;
        return Ok(Some((in_len, 0)));
    }
    if block_size_u64 == 0 {
        return Err(Error::CorruptStream("corrupt UC header (block_size)".into()));
    }
    let block_size = usize::try_from(block_size_u64)
        .map_err(|_| Error::CorruptStream("corrupt UC header (block_size)".into()))?;
    let num_blocks = usize::try_from(num_blocks_u64)
        .map_err(|_| Error::CorruptStream("corrupt UC header (num_blocks)".into()))?;
    let expected_blocks = orig_size.div_ceil(block_size_u64);
    if num_blocks_u64 != expected_blocks {
        return Err(Error::CorruptStream("corrupt UC header (num_blocks)".into()));
    }
    let table_bytes = num_blocks_u64
        .checked_mul(4)
        .ok_or_else(|| Error::CorruptStream("corrupt UC header (num_blocks)".into()))?;
    let table_end = (HEADER_SIZE as u64)
        .checked_add(table_bytes)
        .ok_or_else(|| Error::CorruptStream("corrupt UC header (num_blocks)".into()))?;
    if in_len < table_end {
        return Err(Error::CorruptStream("truncated UC header".into()));
    }
    let mut reader = BufReader::with_capacity(STREAM_IO_BUF, in_file);
    let next_len = |reader: &mut BufReader<File>| -> Result<u32> {
        let mut len = [0u8; 4];
        reader
            .read_exact(&mut len)
            .map_err(|e| io_err(format_args!("read {in_path}"), e))?;
        Ok(u32::from_le_bytes(len))
    };
    // Read the block table first: the largest block says what a worker needs.
    let (mut data_bytes, mut max_comp) = (0u64, 0u32);
    for _ in 0..num_blocks {
        let len = next_len(&mut reader)?;
        data_bytes = data_bytes
            .checked_add(len as u64)
            .ok_or_else(|| Error::CorruptStream("truncated UC block data".into()))?;
        max_comp = max_comp.max(len);
    }
    match table_end.saturating_add(data_bytes).cmp(&in_len) {
        std::cmp::Ordering::Greater => {
            return Err(Error::CorruptStream("truncated UC block data".into()));
        }
        std::cmp::Ordering::Less => {
            return Err(Error::CorruptStream("UC trailing bytes".into()));
        }
        std::cmp::Ordering::Equal => {}
    }

    let max_comp = max_comp as usize;
    let max_dst = usize::try_from(orig_size.min(block_size as u64))
        .map_err(|_| Error::CorruptStream("corrupt UC header (block_size)".into()))?;
    let need = |workers: usize| {
        // Each worker holds a block, coded and decoded. Of the `workers + 2` in flight, two
        // more wait on either side.
        let waiting = if workers > 1 { max_comp.max(max_dst).saturating_mul(2) } else { 0 };
        block_work_bytes(level, max_dst)
            .saturating_add(max_comp)
            .saturating_add(max_dst)
            .saturating_mul(workers)
            .saturating_add(waiting)
            // The block table and the two file buffers.
            .saturating_add(num_blocks.saturating_mul(4))
            .saturating_add(2 * STREAM_IO_BUF)
    };
    let nw = bounded_workers(threads, num_blocks, level_cfg(level).hash_mb);
    let nw = crate::workers_within(UC_ARCHIVE, nw, max_mem_bytes, need)?;

    reader
        .seek(SeekFrom::Start(HEADER_SIZE as u64))
        .map_err(|e| io_err(format_args!("seek {in_path}"), e))?;
    let mut blens = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        let len = next_len(&mut reader)?;
        // The table is read twice: refuse a file that changed in between.
        if len as usize > max_comp {
            return Err(Error::CorruptStream("truncated UC block data".into()));
        }
        blens.push(len);
    }

    let mut writer = BufWriter::with_capacity(STREAM_IO_BUF, create()?);
    let mut run_crc = 0u32;
    let mut written = 0u64;

    if nw <= 1 {
        let mut comp = try_alloc_zeroed(max_comp, "UC block allocation failed")?;
        let mut dst = try_alloc_zeroed(max_dst, "UC block allocation failed")?;
        for &blen in &blens {
            let blen_u = blen as usize;
            let dst_len = (orig_size - written).min(block_size as u64) as usize;
            if dst_len > 0 && blen_u != dst_len && blen_u < 2 {
                return Err(Error::CorruptStream("corrupt UC block".into()));
            }
            let comp = &mut comp[..blen_u];
            reader
                .read_exact(comp)
                .map_err(|e| io_err(format_args!("read {in_path}"), e))?;
            if !decompress_block(comp, &mut dst[..dst_len], level) {
                return Err(Error::CorruptStream("corrupt UC block".into()));
            }
            run_crc = crc32_update(run_crc, &dst[..dst_len]);
            writer.write_all(&dst[..dst_len]).map_err(|e| io_err("write output", e))?;
            written += dst_len as u64;
        }
    } else {
        struct DecPipe {
            in_q: VecDeque<(usize, Vec<u8>, usize)>,
            ready: BTreeMap<usize, Vec<u8>>,
            next_write: usize,
            reader_done: bool,
            err: Option<Error>,
        }
        let max_inflight = nw + 2;
        let pipe = Mutex::new(DecPipe {
            in_q: VecDeque::with_capacity(max_inflight),
            ready: BTreeMap::new(),
            next_write: 0,
            reader_done: false,
            err: None,
        });
        let cv_space = Condvar::new();
        let cv_work = Condvar::new();
        let cv_out = Condvar::new();
        let stop = || {
            lock(&pipe).err = Some(Error::CorruptStream("a UC decoder thread panicked".into()));
            cv_space.notify_all();
            cv_work.notify_all();
            cv_out.notify_all();
        };

        std::thread::scope(|s| {
            let _end = crate::EndOnPanic(&stop);
            // Reader thread: feeds compressed blocks under bounded `nw + 2` in-flight cap.
            s.spawn(|| {
                let _end = crate::EndOnPanic(&stop);
                let mut rem = orig_size;
                for (b, &blen) in blens.iter().enumerate() {
                    {
                        let mut st = lock(&pipe);
                        while st.err.is_none() && b.saturating_sub(st.next_write) >= max_inflight {
                            st = wait(&cv_space, st);
                        }
                        if st.err.is_some() {
                            break;
                        }
                    }
                    let dst_len = rem.min(block_size as u64) as usize;
                    rem -= dst_len as u64;
                    let blen_u = blen as usize;
                    if dst_len > 0 && blen_u != dst_len && blen_u < 2 {
                        let mut st = lock(&pipe);
                        if st.err.is_none() {
                            st.err = Some(Error::CorruptStream("corrupt UC block".into()));
                        }
                        break;
                    }
                    let mut comp = match try_alloc_zeroed(blen_u, "UC block allocation failed") {
                        Ok(v) => v,
                        Err(e) => {
                            let mut st = lock(&pipe);
                            if st.err.is_none() {
                                st.err = Some(e);
                            }
                            break;
                        }
                    };
                    if let Err(e) = reader.read_exact(&mut comp) {
                        let mut st = lock(&pipe);
                        if st.err.is_none() {
                            st.err = Some(io_err(format_args!("read {in_path}"), e));
                        }
                        break;
                    }
                    let mut st = lock(&pipe);
                    if st.err.is_some() {
                        break;
                    }
                    st.in_q.push_back((b, comp, dst_len));
                    cv_work.notify_one();
                }
                let mut st = lock(&pipe);
                st.reader_done = true;
                cv_work.notify_all();
                cv_out.notify_all();
            });

            // Decompression workers.
            for _ in 0..nw {
                s.spawn(|| loop {
                    let _end = crate::EndOnPanic(&stop);
                    let job = {
                        let mut st = lock(&pipe);
                        loop {
                            if st.err.is_some() {
                                return;
                            }
                            if let Some(j) = st.in_q.pop_front() {
                                break Some(j);
                            }
                            if st.reader_done {
                                break None;
                            }
                            st = wait(&cv_work, st);
                        }
                    };
                    let Some((b, comp, dst_len)) = job else {
                        break;
                    };
                    #[cfg(test)]
                    crate::pipeline_tests::hit(in_path, b);
                    let mut dst = match try_alloc_zeroed(dst_len, "UC output allocation failed") {
                        Ok(v) => v,
                        Err(e) => {
                            let mut st = lock(&pipe);
                            if st.err.is_none() {
                                st.err = Some(e);
                            }
                            cv_space.notify_all();
                            cv_work.notify_all();
                            cv_out.notify_all();
                            break;
                        }
                    };
                    let ok = decompress_block(&comp, &mut dst, level);
                    drop(comp);
                    let mut st = lock(&pipe);
                    if st.err.is_some() {
                        break;
                    }
                    if !ok {
                        st.err = Some(Error::CorruptStream("corrupt UC block".into()));
                        cv_space.notify_all();
                        cv_work.notify_all();
                        cv_out.notify_all();
                        break;
                    }
                    st.ready.insert(b, dst);
                    if b == st.next_write {
                        cv_out.notify_one();
                    }
                });
            }

            // Main thread verifies CRC incrementally and writes raw blocks in order.
            for b in 0..num_blocks {
                let dst: std::result::Result<Vec<u8>, ()> = {
                    let mut st = lock(&pipe);
                    loop {
                        if let Some(done) = st.ready.remove(&b) {
                            break Ok(done);
                        }
                        if st.err.is_some() {
                            break Err(());
                        }
                        st = wait(&cv_out, st);
                    }
                };
                match dst {
                    Ok(done) => {
                        run_crc = crc32_update(run_crc, &done);
                        written += done.len() as u64;
                        if let Err(e) = writer.write_all(&done) {
                            let mut st = lock(&pipe);
                            st.err = Some(io_err("write output", e));
                            cv_space.notify_all();
                            cv_work.notify_all();
                            break;
                        }
                        drop(done);
                        let mut st = lock(&pipe);
                        st.next_write = b + 1;
                        cv_space.notify_one();
                    }
                    Err(()) => break,
                }
            }
        });

        let st = pipe.into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = st.err {
            return Err(e);
        }
    }

    writer.flush().map_err(|e| io_err("flush output", e))?;
    if written != orig_size {
        return Err(Error::CorruptStream("UC size mismatch".into()));
    }
    if run_crc != crc {
        return Err(Error::CorruptStream("CRC mismatch: corrupt UC input".into()));
    }
    Ok(Some((in_len, orig_size)))
}

/// Budgeted High codec for one transformed segment.
pub struct CcCodec;

impl crate::traits::Block for CcCodec {
    const TIER: uz_kernels::Tier = uz_kernels::Tier::High;
    const MAX_LEVEL: i32 = 9;
    fn fits(plan: &uz_kernels::MemoryPlan, len: usize, level: i32) -> bool {
        encode_fits(plan, len, level)
    }
    fn decode_fits(plan: &uz_kernels::MemoryPlan, len: usize, level: i32) -> bool {
        decode_fits(plan, len, level)
    }
    fn encode(data: &[u8], level: i32) -> Vec<u8> {
        compress_block_impl(data, level, false, qp_level(level))
    }
    fn encode_into_mt(
        data: &[u8],
        level: i32,
        _plan: &uz_kernels::MemoryPlan,
        spare: &uz_kernels::SpareThreads,
        out: &mut Vec<u8>,
    ) {
        out.extend_from_slice(&compress_block_impl_mt(
            data,
            level,
            false,
            qp_level(level),
            Some(spare),
        ));
    }
    fn decode(data: &[u8], len: usize, level: i32) -> Result<Vec<u8>> {
        // `decompress_block` rejects the flag at levels where encoders never set it.
        if data.first().map(|&b| b & !FLAG_QP_MIXER) != Some(PrepKind::None as u8) {
            return Err(Error::CorruptStream(
                "invalid context mixing segment".into(),
            ));
        }
        let mut out = vec![0; len];
        if !decompress_block(data, &mut out, level) {
            return Err(Error::CorruptStream("invalid context mixing block".into()));
        }
        Ok(out)
    }
}

// ---- Exact heap bounds of the budgeted High codec ----------------------------------------
//
// These functions say what each profile holds. `CcCodec::fits` admits the highest profile whose
// bound fits the plan's room (`encode_fits`), and the scheduler sizes its worker count from them.

/// Bounded segment header (`traits::bounded::HEADER`): tier, profile, length, CRC-32.
const SEG_HEADER: usize = 10;
/// Small blocks beside the tables: the header `Vec` before it grows (16 bytes), a `Vec` that
/// a trim reallocates, and rounding. 1 KiB covers them with room to spare.
const SMALL_BYTES: usize = 1 << 10;

/// Heap bytes the level-`level` predictor allocates when `CcCodec` codes or decodes with it
/// (levels 3 and up carry the adaptive blend). Level 0 (stored) allocates no model.
pub fn model_bytes(level: i32) -> usize {
    if level <= 0 {
        0
    } else {
        model::model_heap_bytes(level, qp_level(level))
    }
}

/// Most heap `CcCodec::encode_segment` holds for a `len`-byte segment coded at `level`
/// (0 = stored), the input segment included. Saturates instead of wrapping.
///
/// The phases, after the input: the model with the coder buffer (`len + 64` bytes, rounded to
/// a cache line); the coder buffer with the coded copy (`< len`); the coded copy with the
/// grown payload (`len + 10`); and a trim of the payload, which may hold it twice.
pub fn encode_bytes(level: i32, len: usize) -> usize {
    let payload = len.saturating_add(SEG_HEADER);
    let coded = common::aligned_bytes(len.saturating_add(64));
    let model_phase = if level <= 0 {
        0
    } else {
        model_bytes(level).saturating_add(coded)
    };
    let copy_phase = coded.saturating_add(len);
    let grow_phase = len.saturating_add(payload);
    let shrink_phase = payload.saturating_mul(2);
    [model_phase, copy_phase, grow_phase, shrink_phase]
        .into_iter()
        .fold(0, usize::max)
        .saturating_add(len)
        .saturating_add(SMALL_BYTES)
}

/// Most heap `CcCodec::decode_segment` holds for a `payload_len`-byte payload that decodes to
/// `len` bytes at `level` (0 = stored), the payload included: the model and the output.
pub fn decode_bytes(level: i32, len: usize, payload_len: usize) -> usize {
    payload_len
        .saturating_add(len)
        .saturating_add(model_bytes(level))
        .saturating_add(SMALL_BYTES)
}

/// Heap a High plan leaves the codec of one segment: the whole plan but its I/O scratch,
/// which covers what the worker holds beside the codec (reader carry, thread stack).
pub fn codec_room(plan: &uz_kernels::MemoryPlan) -> usize {
    plan.budget.max_bytes.saturating_sub(plan.budget.io_scratch_bytes)
}

/// Whether the profile-`level` encoder of a `len`-byte segment, everything it holds counted
/// ([`encode_bytes`]), stays within the room of `plan`.
pub fn encode_fits(plan: &uz_kernels::MemoryPlan, len: usize, level: i32) -> bool {
    encode_bytes(level, len) <= codec_room(plan)
}

/// Whether a `len`-byte segment coded at profile `level` decodes within the room of `plan`.
/// A coded payload is shorter than `len`, so [`decode_bytes`] with `len` bounds it. Needs
/// less than [`encode_fits`]: a plan that coded a profile decodes it, and so does any plan the
/// legacy rule (`(hash_mb + 12) MiB + 16 << match_bits` in 48 % of the plan) admitted.
pub fn decode_fits(plan: &uz_kernels::MemoryPlan, len: usize, level: i32) -> bool {
    decode_bytes(level, len, len) <= codec_room(plan)
}

/// Highest profile `CcCodec` can select for a segment of any length under a plan computed
/// from `budget` (the scheduler computes one per segment from its length), or 0 when only
/// stored segments fit. A shorter segment needs less, so the one-byte segment admits the most.
pub fn max_profile(budget: usize, level: i32) -> i32 {
    let plan = uz_kernels::MemoryPlan::compute(budget, 1, uz_kernels::StreamKind::Generic, uz_kernels::Tier::High);
    (1..=level.clamp(1, 9))
        .rev()
        .find(|&l| encode_fits(&plan, 1, l))
        .unwrap_or(0)
}

/// Most heap an encoder holds for a segment of at most `len` bytes under a plan computed
/// from `budget` at requested `level`: storing, or the worst profile it may select. A profile
/// is selected only while it fits the plan's room, so none holds more than that room.
pub fn encode_reservation(budget: usize, level: i32, len: usize) -> usize {
    let plan = uz_kernels::MemoryPlan::compute(budget, len, uz_kernels::StreamKind::Generic, uz_kernels::Tier::High);
    let room = codec_room(&plan);
    (1..=max_profile(budget, level))
        .map(|l| encode_bytes(l, len).min(room))
        .fold(encode_bytes(0, len), usize::max)
}

/// Profile a High segment payload records (0 = stored), or `None` if it is no High payload.
pub fn recorded_profile(payload: &[u8]) -> Option<i32> {
    match payload {
        [tier, level, ..] if *tier == uz_kernels::Tier::High as u8 => Some(i32::from(*level)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_empty_and_small() {
        for level in [1, 2, 3, 5, 8] {
            let empty = compress(&[], level, 1);
            assert_eq!(decompress(&empty, 1).unwrap(), Vec::<u8>::new());

            let small = b"hello world! hello world! hello world!";
            let comp = compress(small, level, 1);
            assert_eq!(decompress(&comp, 1).unwrap(), small);
        }
    }

    #[test]
    fn qp_flag_wire_rules() {
        use crate::traits::Block;
        let mut data = Vec::new();
        for i in 0..3000u32 {
            data.extend_from_slice(format!("<w id=\"{}\">word{} ", i % 97, (i * 7) % 31).as_bytes());
        }
        for level in 1..=9 {
            // Current encoder: the flag is set exactly at levels 3..=9.
            let blk = CcCodec::encode(&data, level);
            assert!(blk.len() < data.len(), "level {level}");
            assert_eq!(blk[0] & FLAG_QP_MIXER != 0, level >= 3, "level {level}");
            assert_eq!(CcCodec::decode(&blk, data.len(), level).unwrap(), data, "level {level}");
            // Legacy (unflagged) blocks keep decoding at every level.
            let legacy = compress_block_impl(&data, level, false, false);
            assert_eq!(legacy[0], PrepKind::None as u8, "level {level}");
            assert_eq!(CcCodec::decode(&legacy, data.len(), level).unwrap(), data, "level {level}");
            if level >= 3 {
                assert_ne!(legacy, blk, "level {level}");
            } else {
                assert_eq!(legacy, blk, "level {level}");
                // A flag at levels 1..=2 is corrupt.
                let mut bad = blk.clone();
                bad[0] |= FLAG_QP_MIXER;
                assert!(CcCodec::decode(&bad, data.len(), level).is_err(), "level {level}");
                let mut out = vec![0u8; data.len()];
                assert!(!decompress_block(&bad, &mut out, level), "level {level}");
            }
            // UC blocks (with preprocessing) follow the same rule.
            let uc = compress_block(&data, level);
            assert_eq!(uc[0] & FLAG_QP_MIXER != 0, level >= 3, "level {level}");
            let mut out = vec![0u8; data.len()];
            assert!(decompress_block(&uc, &mut out, level), "level {level}");
            assert_eq!(out, data, "level {level}");
        }
        // Unknown prep kinds stay corrupt with or without the flag.
        let mut out = vec![0u8; 8];
        assert!(!decompress_block(&[3, 0, 0], &mut out, 5));
        assert!(!decompress_block(&[0x83, 0, 0], &mut out, 5));
    }

    #[test]
    fn roundtrip_text_wrt_and_exe() {
        // Text big enough to trigger WRT (> 4096 bytes)
        let mut text = Vec::new();
        for i in 0..200 {
            text.extend_from_slice(
                format!(
                    "The quick brown fox jumps over the lazy dog number {}. Compression testing with repeated words and capitalization.\n",
                    i
                )
                .as_bytes(),
            );
        }
        for level in [1, 2, 5, 7] {
            let comp = compress(&text, level, 1);
            assert!(comp.len() < text.len());
            assert_eq!(decompress(&comp, 1).unwrap(), text);
        }

        // Synthetic x86 E8/E9 stream (> 16384 bytes) to exercise EXE filter
        let mut exe = vec![0x90u8; 20000];
        for i in (0..19000).step_by(20) {
            exe[i] = if i % 40 == 0 { 0xE8 } else { 0xE9 };
            exe[i + 1] = (i & 0xFF) as u8;
            exe[i + 2] = ((i >> 8) & 0xFF) as u8;
            exe[i + 3] = 0x01;
            exe[i + 4] = 0x00;
        }
        let comp = compress(&exe, 1, 1);
        assert_eq!(decompress(&comp, 1).unwrap(), exe);
    }

    #[test]
    fn reject_legacy_uc_versions_and_p0_guards() {
        // Legacy UC v2, v3, and v4 headers must be rejected with Error::Unsupported.
        for ver in [2u8, 3u8, 4u8] {
            let mut hdr = vec![0u8; HEADER_SIZE];
            hdr[0] = b'U';
            hdr[1] = b'C';
            hdr[2] = ver;
            hdr[3] = 5;
            assert!(
                matches!(decompress(&hdr, 1), Err(Error::Unsupported(_))),
                "legacy UC v{ver} should be rejected"
            );
        }

        // P0: empty WRT dictionary word must be rejected cleanly (no panic on cap==1).
        let bad_wrt = [1u8, 0u8, b'\n', 0xFEu8, 0x80u8];
        let mut out = vec![0u8; 4];
        assert!(!wrt_decode(&bad_wrt, &mut out));

        // Verify AVX2 exe_encode/exe_decode_inplace matches scalar bit-for-bit on overlapping E8/E9 mutations.
        let mut buf = vec![0u8; 257];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = match i % 7 {
                0 => 0xE8,
                1 => 0xE7, // adding i can turn this into 0xE8/0xE9!
                2 => 0xE9,
                4 => 0x00,
                5 => 0xFF,
                _ => (i as u8).wrapping_mul(37),
            };
        }
        let mut expected = buf.clone();
        for i in 0..=expected.len() - 5 {
            if expected[i] == 0xE8 || expected[i] == 0xE9 {
                let b4 = expected[i + 4];
                if b4 == 0x00 || b4 == 0xFF {
                    let mut v = (expected[i + 1] as u32)
                        | ((expected[i + 2] as u32) << 8)
                        | ((expected[i + 3] as u32) << 16);
                    v = v.wrapping_add(i as u32) & 0x00FF_FFFF;
                    expected[i + 1] = (v & 255) as u8;
                    expected[i + 2] = ((v >> 8) & 255) as u8;
                    expected[i + 3] = ((v >> 16) & 255) as u8;
                }
            }
        }
        let mut encoded = exe_encode(&buf);
        assert_eq!(encoded, expected);
        exe_decode_inplace(&mut encoded);
        assert_eq!(encoded, buf);
    }

    /// A `UC` archive cut in `block_size` pieces, whatever its level uses.
    fn archive_of(data: &[u8], level: i32, block_size: usize) -> Vec<u8> {
        let blocks: Vec<Vec<u8>> =
            data.chunks(block_size).map(|block| compress_block(block, level)).collect();
        let mut arc = vec![b'U', b'C', FORMAT_VER, level as u8];
        arc.extend_from_slice(&(data.len() as u64).to_le_bytes());
        arc.extend_from_slice(&crc32(data).to_le_bytes());
        arc.extend_from_slice(&(block_size as u32).to_le_bytes());
        arc.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
        for block in &blocks {
            arc.extend_from_slice(&(block.len() as u32).to_le_bytes());
        }
        arc.extend(blocks.concat());
        arc
    }

    #[test]
    fn a_byte_after_the_last_block_is_refused() {
        let dir = std::env::temp_dir().join(format!("ultrazip_cc_trailing_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |file: &str| dir.join(file).to_str().unwrap().to_string();
        let (coded, out) = (path("coded"), path("out"));

        let text = b"an archive ends with its last block. ".repeat(3000);
        for (archive, data) in [(archive_of(&text, 1, 50_000), &text[..]), (archive_of(&[], 1, 50_000), &[])] {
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
        // Two workers keep four blocks in flight: with five, the reader waits for room. The
        // archive to decode has smaller blocks, to be quick.
        let mut data: Vec<u8> = Vec::new();
        for i in 0u32.. {
            data.extend_from_slice(format!("record {i} of the pipeline test, {} ", i % 97).as_bytes());
            if data.len() > (8 << 20) * 4 {
                break;
            }
        }
        let small = data.len().div_ceil(7);
        let archive = archive_of(&data, 1, small);
        crate::pipeline_tests::Pipelines {
            name: "cc",
            compress: compress_file_streaming,
            decompress: decompress_file_streaming,
        }
        .check(2, (&data, 5), (&archive, 7), |arc| {
            // The first block claims an unknown filter.
            arc[HEADER_SIZE + 7 * 4] = 3;
        });
    }

    #[test]
    fn streaming_file_io_exact_parity() {
        let dir = std::env::temp_dir().join(format!("ultrazip_cc_stream_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let in_p = dir.join("in.bin");
        let arc_p = dir.join("out.uc");
        let dec_p = dir.join("dec.bin");
        let in_s = in_p.to_str().unwrap();
        let arc_s = arc_p.to_str().unwrap();
        let dec_s = dec_p.to_str().unwrap();

        // 1) Empty file roundtrip
        std::fs::write(&in_p, []).unwrap();
        let (orig_sz, arc_sz) = compress_file_streaming(in_s, arc_s, 1, 1).unwrap();
        assert_eq!(orig_sz, 0);
        assert_eq!(arc_sz, HEADER_SIZE as u64);
        assert_eq!(std::fs::read(&arc_p).unwrap(), compress(&[], 1, 1));
        assert_eq!(decompress_file_streaming(arc_s, dec_s, 1).unwrap(), Some((arc_sz, 0)));
        assert!(std::fs::read(&dec_p).unwrap().is_empty());

        // 2) Multi-block (> 8 MB for L1) 1T and 4T exact wire-parity with in-memory compress/decompress
        let mut data = vec![0u8; (8 << 20) + 123_457];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        std::fs::write(&in_p, &data).unwrap();
        let mem_arc = compress_staged(&data, data.len(), crc32(&data), 0, 1, 1);

        for threads in [1usize, 4usize] {
            let (in_b, out_b) = compress_file_streaming(in_s, arc_s, 1, threads).unwrap();
            assert_eq!(in_b, data.len() as u64);
            let stream_arc = std::fs::read(&arc_p).unwrap();
            assert_eq!(out_b, stream_arc.len() as u64);
            assert_eq!(stream_arc, mem_arc, "streaming wire mismatch (threads={threads})");
            assert_eq!(decompress(&stream_arc, threads).unwrap(), data);

            let res = decompress_file_streaming(arc_s, dec_s, threads).unwrap();
            assert_eq!(res, Some((out_b, data.len() as u64)));
            assert_eq!(std::fs::read(&dec_p).unwrap(), data);
        }

        // 3) repr_id != 0 must return Ok(None) cleanly
        let mut fake_repr = mem_arc.clone();
        fake_repr[3] = (1u8 & 0x0F) | (1u8 << 4);
        std::fs::write(&arc_p, &fake_repr).unwrap();
        assert_eq!(decompress_file_streaming(arc_s, dec_s, 1).unwrap(), None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
