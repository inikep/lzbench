// Ultra-LZ ("UL" v7) fast LZ77 + Huffman/FSE (mode 2) & rANS (mode 1) lossless compressor/decompressor.

#[doc(hidden)]
pub mod audit;
pub mod bt_opt;
pub mod fast_lz;
pub mod rans;

mod emit;
mod fast_block;
mod fast_opt;
mod lit_kl;
mod opt_block;
mod opt_dp;
mod opt_search;
mod price_update;
mod row_score;

use core::hint::select_unpredictable;
use core::mem::MaybeUninit;
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use uz_kernels::{Error, Result, SpareThreads};
use crate::util::prefetch_t0;
use uz_transforms::bcj::{self, BcjKind};
use uz_transforms::repr;
use uz_kernels::crc32::{crc32, crc32_update};
use bt_opt::{
    build_prev_ctx_map, len_to_slot, BTMatchFinder, Match, OptNode, PriceModel, LEN_TABLES,
    PREV2_CLS4, PRICE_SCALE,
};
use rans::{
    byte_counts, eg_bits, get_u32, get_u64, log2_q12, log2_u16, put_u32, put_u64,
    rans4_decode_prefix_with_hist, rans4_decode_with_hist, rans4_encode_counted,
    rans4_encode_with_hist, rans4q_class8_counts, rans4q_class_counts, rans4q_class_decode,
    rans4q_class_encode, Rans2CtxDecoder, Rans2CtxScratch, RansDecTable, TableEffort, TableHistory,
};
#[cfg(test)]
use rans::{rans4_decode, rans4_encode};

// One flat namespace over several files: these see this module's items through
// `use super::*`, and each other's `pub(super)` ones through the globs below.
use emit::*;
use fast_opt::FastOptState;
use lit_kl::*;
use opt_block::*;
pub use opt_block::turbo_helper_bytes;
use opt_dp::*;
use opt_search::*;
use price_update::*;
use row_score::*;

const UL_VERSION: u8 = 7;
const UL_HEADER: usize = 20; // "UL" | ver | flags | orig_size(8) | crc32(4) | nchunks(4)
const FAST_BLOCK_SIZE: usize = 256 * 1024;
const BCJ_SEG_SIZE: usize = 256 * 1024;

#[cold]
fn io_err(ctx: impl std::fmt::Display, e: std::io::Error) -> Error {
    Error::Io(std::io::Error::new(e.kind(), format!("{ctx}: {e}")))
}

/// Reads a little-endian `u16` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 2 bytes.
#[inline(always)]
unsafe fn load_u16_le(p: *const u8) -> u16 {
    // SAFETY: caller guarantees `p` is valid for 2 bytes; `read_unaligned` has no alignment need.
    u16::from_le(unsafe { core::ptr::read_unaligned(p as *const u16) })
}

/// Reads a little-endian `u32` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 4 bytes.
#[inline(always)]
unsafe fn load_u32_le(p: *const u8) -> u32 {
    // SAFETY: caller guarantees `p` is valid for 4 bytes; `read_unaligned` has no alignment need.
    u32::from_le(unsafe { core::ptr::read_unaligned(p as *const u32) })
}

/// Reads a little-endian `u64` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 8 bytes.
#[inline(always)]
unsafe fn load_u64_le(p: *const u8) -> u64 {
    // SAFETY: caller guarantees `p` is valid for 8 bytes; `read_unaligned` has no alignment need.
    u64::from_le(unsafe { core::ptr::read_unaligned(p as *const u64) })
}

#[inline(always)]
fn put_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
fn get_varint_u32(src: &[u8], bp: &mut usize) -> Option<u32> {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        let &b = src.get(*bp)?;
        *bp += 1;
        if shift == 28 && b >= 16 {
            return None;
        }
        val |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
}

/// Recovers a `MutexGuard` even if another thread panicked while holding the lock: the
/// pipeline state stays structurally valid, and `crate::EndOnPanic` ends the other threads
/// so that `std::thread::scope` can re-raise the panic. Poisoning must not add a second one.
#[inline]
fn lock_pipe<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// `Condvar::wait` that tolerates poisoning (see `lock_pipe`).
#[inline]
fn wait_pipe<'a, T>(cv: &Condvar, g: std::sync::MutexGuard<'a, T>) -> std::sync::MutexGuard<'a, T> {
    cv.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Consumes a `Mutex` after all threads joined, tolerating poisoning (see `lock_pipe`).
#[inline]
fn into_inner_pipe<T>(m: Mutex<T>) -> T {
    m.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner)
}

// Exact 25-bit bijective x86 E8/E9 (CALL/JMP rel32 <-> abs32) filter.
fn should_use_bcj_x86(p: &[u8]) -> bool {
    p.len() >= 32768 && bcj::detect(p) == Some(BcjKind::X86)
}

fn bcj_x86_encode(p: &mut [u8]) {
    let n = p.len();
    let mut guard_until: usize = 0;
    let mut i: usize = 0;
    while i + 5 <= n {
        if p[i] == 0xE8 || p[i] == 0xE9 {
            if i >= guard_until {
                let v = get_u32(&p[i + 1..]);
                let u = v.wrapping_add(0x0100_0000);
                if (u & 0xFE00_0000) == 0 {
                    let u = u.wrapping_add((i + 5) as u32) & 0x01FF_FFFF;
                    let out = u.wrapping_sub(0x0100_0000).to_le_bytes();
                    p[i + 1..i + 5].copy_from_slice(&out);
                    i += 5;
                    continue;
                }
            }
            guard_until = i + 5;
        }
        i += 1;
    }
}

fn bcj_x86_decode(p: &mut [u8]) {
    let n = p.len();
    let mut guard_until: usize = 0;
    let mut i: usize = 0;
    while i + 5 <= n {
        if p[i] == 0xE8 || p[i] == 0xE9 {
            if i >= guard_until {
                let v = get_u32(&p[i + 1..]);
                let u = v.wrapping_add(0x0100_0000);
                if (u & 0xFE00_0000) == 0 {
                    let u = u.wrapping_sub((i + 5) as u32) & 0x01FF_FFFF;
                    let out = u.wrapping_sub(0x0100_0000).to_le_bytes();
                    p[i + 1..i + 5].copy_from_slice(&out);
                    i += 5;
                    continue;
                }
            }
            guard_until = i + 5;
        }
        i += 1;
    }
}

// Offset slot table (AoS for single cache-line fetch: 2 slots per power of 2, up to 2^31).
#[repr(C)]
#[derive(Clone, Copy)]
struct OffEntry {
    base: u32,
    ebits: u32,
}

const OFF_TABLES: [OffEntry; 64] = {
    let mut entries = [OffEntry { base: 0, ebits: 0 }; 64];
    let mut s = 0;
    while s < 4 {
        entries[s] = OffEntry {
            base: (s as u32) + 1,
            ebits: 0,
        };
        s += 1;
    }
    while s < 64 {
        let eb = (s >> 1) - 1;
        let b = ((2 + (s & 1)) as u32) << eb;
        entries[s] = OffEntry {
            base: b + 1,
            ebits: eb as u32,
        };
        s += 1;
    }
    entries
};

// Packed u32 per token:
// bits [0..1] = llc, [2..5] = mlc, [6..8] = otype, [9] = is_shortrep, [10..13] = match length (13 =
// escaped, 1 = short repeat), [16..17] = off_ctx (ls = mlc.min(3)).
const TOK_LUT: [u32; 256] = {
    let mut entry = [0u32; 256];
    let mut t = 0;
    while t < 240 {
        let ot = (t / 48) as u32;
        let rem = (t as u32) - ot * 48;
        let mlc = rem >> 2;
        let llc = rem & 3;
        let ls = if mlc < 3 { mlc } else { 3 };
        entry[t] = llc | (mlc << 2) | (ot << 6) | ((mlc + 2) << 10) | (ls << 16);
        t += 1;
    }
    while t < 244 {
        let llc = (t - 240) as u32;
        entry[t] = llc | (1u32 << 9) | (1u32 << 10);
        t += 1;
    }
    while t < 256 {
        entry[t] = (4u32 << 6) | (2u32 << 10) | (3u32 << 16);
        t += 1;
    }
    entry
};

#[inline(always)]
fn offset_to_slot(offset: u32) -> (u8, u32, u8) {
    let d = offset - 1;
    if d < 4 {
        return (d as u8, 0, 0);
    }
    let lg = 31 - d.leading_zeros();
    let slot = ((lg << 1) + ((d >> (lg - 1)) & 1)) as u8;
    let eb = (lg - 1) as u8;
    let extra_val = d & ((1u32 << eb) - 1);
    (slot, extra_val, eb)
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.bits = 0;
    }

    #[inline(always)]
    fn put(&mut self, v: u32, n: u32) {
        self.acc |= (v as u64) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            put_u32(&mut self.buf, self.acc as u32);
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    fn flush(&mut self) {
        while self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.bits = 0;
        self.acc = 0;
    }
}

/// Length of the common prefix of `a[..]` and `b[..end - b]`.
///
/// # Safety
/// `b <= end`, `b..end` must be readable, and `a` must be readable for `end - b` bytes
/// (8-byte loads are only issued while at least 8 bytes remain before `end`).
#[inline(always)]
unsafe fn match_len_fast(mut a: *const u8, mut b: *const u8, end: *const u8) -> usize {
    let start = b;
    // SAFETY: loads stay within `b..end` and the equally long range starting at `a`
    // (caller contract); 8-byte loads require `end - b >= 8`.
    unsafe {
        while (end as usize).wrapping_sub(b as usize) >= 8 {
            let diff = load_u64_le(a) ^ load_u64_le(b);
            if diff != 0 {
                return (b as usize - start as usize) + (diff.trailing_zeros() >> 3) as usize;
            }
            a = a.add(8);
            b = b.add(8);
        }
        while b < end && *a == *b {
            a = a.add(1);
            b = b.add(1);
        }
    }
    b as usize - start as usize
}

#[derive(Clone, Copy)]
struct Seq {
    ll: u32,
    ml: u32, // 1 = short-rep (rep0), >= 2 = normal/rep match
    off_type_and_off: u32, // bits 29..31: off_type (0..=4), bits 0..28: off (<= 1 << 27)
}

const _: () = assert!(core::mem::size_of::<Seq>() == 12);

impl Seq {
    #[inline(always)]
    fn new(ll: u32, ml: u32, off: u32, off_type: u8) -> Self {
        debug_assert!(off_type <= 4 && off < (1 << 29));
        Self {
            ll,
            ml,
            off_type_and_off: (u32::from(off_type) << 29) | off,
        }
    }

    #[inline(always)]
    fn off(self) -> u32 {
        self.off_type_and_off & ((1 << 29) - 1)
    }

    #[inline(always)]
    fn off_type(self) -> u8 {
        (self.off_type_and_off >> 29) as u8
    }
}

struct LitModeHistScratch {
    cnt256: Box<[[u32; 256]; 256]>,
    cnt_p4raw: [[u32; 256]; 32],
    rows64: Box<[[u32; 256]; 64]>,
    kl_work: KlWork,
    kl_maps: [[u8; 256]; 5],
    kl_o2_maps: [[u8; 1024]; 3],
    kl_nz_sym: Box<[u8; 65536]>,
    costs: ParseCosts,
}

fn boxed_zero_2d_u32<const R: usize>() -> Box<[[u32; 256]; R]> {
    vec![[0u32; 256]; R]
        .into_boxed_slice()
        .try_into()
        .expect("fixed row count")
}

impl LitModeHistScratch {
    fn new() -> Box<Self> {
        Box::new(Self {
            cnt256: boxed_zero_2d_u32::<256>(),
            cnt_p4raw: [[0; 256]; 32],
            rows64: boxed_zero_2d_u32::<64>(),
            kl_work: KlWork::new(),
            kl_maps: [[0; 256]; 5],
            kl_o2_maps: [[0; 1024]; 3],
            kl_nz_sym: vec![0u8; 65536]
                .into_boxed_slice()
                .try_into()
                .expect("65536 bytes"),
            costs: ParseCosts::default(),
        })
    }

    fn clear_p4_counts(&mut self) {
        for row in &mut self.cnt_p4raw {
            row.fill(0);
        }
    }

    fn clear_cnt256_active(&mut self, prev_cnt: &[u32; 256]) {
        for p in 0..256 {
            if prev_cnt[p] != 0 {
                self.cnt256[p].fill(0);
            }
        }
    }

    fn clear_counts(&mut self) {
        for row in self.cnt256.iter_mut() {
            row.fill(0);
        }
        self.clear_p4_counts();
    }
}

struct BlockBuffers {
    lits: Vec<u8>,
    lits_sub: Vec<u8>,
    lit_prev: Vec<u8>,
    lit_pos4: Vec<u8>,
    lit_ctx: Vec<u8>,
    tokens: Vec<u8>,
    off_slots: [Vec<u8>; 4],
    align4: Vec<u8>,
    extra_ll: Vec<u8>,
    extra_ml: Vec<u8>,
    extra_bits: BitWriter,
    rans_scratch: Vec<u16>,
    rans_ctx_scratch: Rans2CtxScratch,
    hist_scratch: Option<Box<LitModeHistScratch>>,
    encoded: Vec<u8>,
    lit_enc: [Vec<u8>; 2],
    hist: Box<TableHistory>,
    pending_hist: Box<TableHistory>,
    hist_seq: Option<Box<TableHistory>>,
    alt_lit01_pb: u8,
    alt_lit01: [u16; 256],
    alt_lit_ctx_pb: [u8; 64],
    alt_lit_ctx: Option<Box<[[u16; 256]; 64]>>,
    alt_lit_map_valid: bool,
    alt_lit_map_nctx: u8,
    alt_lit_map: [u8; 256],
    alt_lit_o2_map_valid: bool,
    alt_lit_o2_map_nctx: u8,
    alt_lit_o2_map: Option<Box<[u8; 1024]>>,
}

/// Grows `v` to hold `total` elements, without the spare room `reserve` adds.
fn reserve_total<T>(v: &mut Vec<T>, total: usize) {
    v.reserve_exact(total.saturating_sub(v.len()));
}

/// Room for the frequency tables and stream headers of one coded block: 64 literal
/// contexts and 9 other streams of at most 770 table bytes each, plus fixed headers.
const BLOCK_TABLE_ROOM: usize = 64 << 10;

/// Largest contents of the buffers of one block. The reservations and the memory bound
/// of the budgeted path both come from these numbers.
#[derive(Clone, Copy)]
struct BlockLimits {
    /// Bytes in the block.
    blk: usize,
    /// Sequences in the block.
    seqs: usize,
    /// Sequences that carry a new offset.
    offs: usize,
    /// Levels 6..=9 try every literal mode and split offsets into an align4 stream.
    all_lit_modes: bool,
    /// Coded block bytes before the raw fallback is taken.
    coded: usize,
}

impl BlockLimits {
    // A coded symbol takes at most its table width plus log2(1 + 2^-4) bits: under
    // 1.4 bytes per literal (11 bits), 1.52 per token (12), 1.27 in the 10-bit streams.
    // A new offset adds at most 25 raw bits. `coded` is the costliest way to fill a block:
    // literals with a length slot every third byte (1.82 bytes per byte), or the shortest
    // sequences with a new offset.

    /// Fast blocks (levels 1..=5): a sequence spans 2 bytes or more, 4 with a new offset
    /// (1.52 + 1.27 + 25 bits per 4 bytes, plus length slots: 1.6 bytes per byte).
    const fn fast(blk: usize) -> Self {
        Self { blk, seqs: blk / 2, offs: blk / 4, all_lit_modes: false, coded: 2 * blk }
    }

    /// Levels 6..=9: short reps span 1 byte, a new offset 2 bytes or more
    /// (1.52 + 2 * 1.27 + 25 bits per 2 bytes, plus length slots: 3.7 bytes per byte).
    const fn opt(blk: usize) -> Self {
        Self { blk, seqs: blk, offs: blk / 2, all_lit_modes: true, coded: blk / 4 * 15 + 16 }
    }

    /// Bytes of `extra_bits`: the raw offset bits, 25 at most. Length bits only appear in
    /// sequences of 13 bytes or more, at a far lower rate per byte.
    const fn extra_bits_bytes(&self) -> usize {
        self.offs * 25 / 8 + 16
    }

    /// One literal stream: 1.4 bytes per literal and its tables.
    const fn lit_stream_bytes(&self) -> usize {
        self.blk / 2 * 3 + BLOCK_TABLE_ROOM
    }

    /// Bytes `BlockBuffers::reserve` and the sequence list hold for these limits.
    const fn bytes(&self) -> usize {
        // A fast block's own lists are charged by its encoder and parser.
        let seq_list = if self.all_lit_modes { self.seqs * core::mem::size_of::<Seq>() } else { 0 };
        let lit_arrays = if self.all_lit_modes { 5 } else { 1 };
        let lit_streams = if self.all_lit_modes { 2 } else { 1 };
        let align4 = if self.all_lit_modes { self.offs } else { 0 };
        seq_list
            + lit_arrays * self.blk
            + self.seqs
            + 4 * self.offs
            + align4
            + self.blk / 4
            + self.blk / 8
            + self.extra_bits_bytes()
            + 2 * (self.blk + 16)
            + self.coded
            + BLOCK_TABLE_ROOM
            + lit_streams * self.lit_stream_bytes()
    }
}

impl BlockBuffers {
    /// Sizes every buffer for its largest contents, so no block reallocates and the
    /// capacities add up to `BlockLimits::bytes` (less the sequence list).
    fn reserve(&mut self, lim: &BlockLimits) {
        reserve_total(&mut self.lits, lim.blk);
        if lim.all_lit_modes {
            for v in [
                &mut self.lits_sub,
                &mut self.lit_prev,
                &mut self.lit_pos4,
                &mut self.lit_ctx,
            ] {
                reserve_total(v, lim.blk);
            }
            reserve_total(&mut self.align4, lim.offs);
            reserve_total(&mut self.lit_enc[1], lim.lit_stream_bytes());
        }
        reserve_total(&mut self.lit_enc[0], lim.lit_stream_bytes());
        reserve_total(&mut self.tokens, lim.seqs);
        for v in &mut self.off_slots {
            reserve_total(v, lim.offs);
        }
        // A sequence with a literal-length slot spans 4 bytes or more, one with a
        // match-length slot 13 or more.
        reserve_total(&mut self.extra_ll, lim.blk / 4);
        reserve_total(&mut self.extra_ml, lim.blk / 8);
        reserve_total(&mut self.extra_bits.buf, lim.extra_bits_bytes());
        reserve_total(&mut self.rans_scratch, lim.blk + 16);
        reserve_total(&mut self.encoded, lim.coded + BLOCK_TABLE_ROOM);
    }

    /// Empties the sequence streams: tokens, offset slots, align4, length slots, raw bits.
    fn clear_seq_streams(&mut self) {
        self.tokens.clear();
        for slots in &mut self.off_slots {
            slots.clear();
        }
        self.align4.clear();
        self.extra_ll.clear();
        self.extra_ml.clear();
        self.extra_bits.clear();
    }

    fn new() -> Self {
        Self {
            lits: Vec::new(),
            lits_sub: Vec::new(),
            lit_prev: Vec::new(),
            lit_pos4: Vec::new(),
            lit_ctx: Vec::new(),
            tokens: Vec::new(),
            off_slots: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            align4: Vec::new(),
            extra_ll: Vec::new(),
            extra_ml: Vec::new(),
            extra_bits: BitWriter::new(),
            rans_scratch: Vec::new(),
            rans_ctx_scratch: Rans2CtxScratch::new(),
            hist_scratch: None,
            encoded: Vec::new(),
            lit_enc: [Vec::new(), Vec::new()],
            hist: TableHistory::new(),
            pending_hist: TableHistory::new(),
            hist_seq: None,
            alt_lit01_pb: 0,
            alt_lit01: [0; 256],
            alt_lit_ctx_pb: [0; 64],
            alt_lit_ctx: None,
            alt_lit_map_valid: false,
            alt_lit_map_nctx: 0,
            alt_lit_map: [0; 256],
            alt_lit_o2_map_valid: false,
            alt_lit_o2_map_nctx: 0,
            alt_lit_o2_map: None,
        }
    }
}

#[inline(always)]
fn apply_rep_update(rep: &mut [u32; 4], otype: u8, off: u32) {
    if otype == 1 {
        rep.swap(0, 1);
    } else if otype == 2 {
        let r = rep[2];
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = r;
    } else if otype == 3 {
        let r = rep[3];
        rep[3] = rep[2];
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = r;
    } else if otype == 4 {
        rep[3] = rep[2];
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = off;
    }
}

/// Literal modes 6 and 7 take a byte shifted right by this many bits as context: its
/// class. The decoder accepts 2 to 64 classes.
const CLASS_SHIFT_MIN: u8 = 2;
const CLASS_SHIFT_MAX: u8 = 7;
/// Below this size the table overhead usually outweighs the context gain.
const FAST_CLASS_MIN_LITS: usize = 4096;

/// Sub-literal positional configurations supported by literal mode 4 (`blk_flags` bits 5..6).
#[cfg(test)]
const POS_SUB_MAX_CFG: u8 = 3;

/// Returns `(nctx, pos_mask, pos_sh, prev_sh)` for `lit_mode == 4` sub-literal configs:
/// 0: pos4_sub16 (legacy), 1: pos4_sub32, 2: pos2_sub32, 3: pos2_sub64.
#[inline(always)]
const fn pos_sub_params(cfg: u8) -> (usize, usize, u32, u32) {
    match cfg {
        0 => (16, 3, 2, 6),
        1 => (32, 3, 3, 5),
        2 => (32, 1, 4, 4),
        _ => (64, 1, 5, 3),
    }
}

/// Bytes one context takes: the entropy of its symbols and its table.
#[inline(always)]
fn score_ctx_bytes<const PROB_BITS: u32, const CLASS: bool>(
    cnt: &[u32],
    tot: u32,
    prev: Option<&[u16]>,
) -> f64 {
    if tot == 0 {
        return 1.0;
    }
    score_row_with_prev::<PROB_BITS, CLASS>(cnt, tot, prev)
}

#[inline(always)]
fn score_ctx_bytes_loss<const PROB_BITS: u32, const CLASS: bool>(
    cnt: &[u32],
    tot: u32,
    prev: Option<&[u16]>,
) -> (f64, f64) {
    if tot == 0 {
        return (1.0, 0.0);
    }
    score_row_with_prev_loss::<PROB_BITS, CLASS>(cnt, tot, prev)
}

#[inline(always)]
fn score_row_with_prev<const PROB_BITS: u32, const CLASS: bool>(
    cnt: &[u32],
    tot: u32,
    prev: Option<&[u16]>,
) -> f64 {
    score_row_with_prev_loss::<PROB_BITS, CLASS>(cnt, tot, prev).0
}

fn class_bytes_loss<const PROB_BITS: u32>(
    rows: &[[u32; 256]],
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
) -> (f64, f64) {
    // Shift byte followed by one compact table per class.
    let mut sum_b = 1.0;
    let mut sum_loss = 0.0;
    for (c, row) in rows.iter().enumerate() {
        let prev = if prev_pb[c] == PROB_BITS as u8 { Some(&prev_rows[c][..]) } else { None };
        let (b, l) = score_row_with_prev_loss::<PROB_BITS, true>(row, row.iter().sum(), prev);
        sum_b += b;
        sum_loss += l;
    }
    (sum_b, sum_loss)
}

/// Stream overhead of a context literal stream: its size and its two states.
const CTX_STREAM_OVERHEAD: f64 = 12.0;

fn pack_tok_prev_map(map: &[u8; 256], nctx: usize, out: &mut Vec<u8>) {
    if nctx == 4 {
        for g in map.chunks_exact(4) {
            out.push((g[0] & 3) | ((g[1] & 3) << 2) | ((g[2] & 3) << 4) | ((g[3] & 3) << 6));
        }
    } else {
        debug_assert_eq!(nctx, 8);
        for g in map.chunks_exact(8) {
            let v = u32::from(g[0] & 7)
                | (u32::from(g[1] & 7) << 3)
                | (u32::from(g[2] & 7) << 6)
                | (u32::from(g[3] & 7) << 9)
                | (u32::from(g[4] & 7) << 12)
                | (u32::from(g[5] & 7) << 15)
                | (u32::from(g[6] & 7) << 18)
                | (u32::from(g[7] & 7) << 21);
            out.extend_from_slice(&v.to_le_bytes()[..3]);
        }
    }
}

fn unpack_tok_prev_map(src: &[u8], bp: &mut usize, nctx: usize, out: &mut [u8; 256]) -> bool {
    if nctx == 4 {
        if *bp + 64 > src.len() {
            return false;
        }
        for (i, &b) in src[*bp..*bp + 64].iter().enumerate() {
            out[4 * i] = b & 3;
            out[4 * i + 1] = (b >> 2) & 3;
            out[4 * i + 2] = (b >> 4) & 3;
            out[4 * i + 3] = (b >> 6) & 3;
        }
        *bp += 64;
        true
    } else if nctx == 8 {
        if *bp + 96 > src.len() {
            return false;
        }
        for (g, chunk) in src[*bp..*bp + 96].chunks_exact(3).enumerate() {
            let v = u32::from(chunk[0])
                | (u32::from(chunk[1]) << 8)
                | (u32::from(chunk[2]) << 16);
            for j in 0..8 {
                out[8 * g + j] = ((v >> (3 * j)) & 7) as u8;
            }
        }
        *bp += 96;
        true
    } else {
        false
    }
}

fn o2_hdr_for_nctx(nctx: usize) -> u8 {
    match nctx {
        16 => 0xC2,
        32 => 0xC3,
        _ => 0xC4,
    }
}

fn pack_kl_o2_map(map: &[u8; 1024], nctx: usize, out: &mut Vec<u8>) {
    if nctx <= 16 {
        for pair in map.chunks_exact(2) {
            out.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
        }
    } else {
        for q in map.chunks_exact(4) {
            let v = u32::from(q[0] & 0x3F)
                | (u32::from(q[1] & 0x3F) << 6)
                | (u32::from(q[2] & 0x3F) << 12)
                | (u32::from(q[3] & 0x3F) << 18);
            out.extend_from_slice(&v.to_le_bytes()[..3]);
        }
    }
}

fn unpack_kl_o2_map(src: &[u8], bp: &mut usize, nctx: usize, out: &mut [u8; 1024]) -> bool {
    if nctx <= 16 {
        if *bp + 512 > src.len() {
            return false;
        }
        let nctx_u8 = nctx as u8;
        for (i, &b) in src[*bp..*bp + 512].iter().enumerate() {
            let lo = b & 0x0F;
            let hi = b >> 4;
            if lo >= nctx_u8 || hi >= nctx_u8 {
                return false;
            }
            out[2 * i] = lo;
            out[2 * i + 1] = hi;
        }
        *bp += 512;
    } else {
        if *bp + 768 > src.len() {
            return false;
        }
        let nctx_u8 = nctx as u8;
        for (g, chunk) in src[*bp..*bp + 768].chunks_exact(3).enumerate() {
            let v = u32::from(chunk[0])
                | (u32::from(chunk[1]) << 8)
                | (u32::from(chunk[2]) << 16);
            for j in 0..4 {
                let c = ((v >> (6 * j)) & 0x3F) as u8;
                if c >= nctx_u8 {
                    return false;
                }
                out[4 * g + j] = c;
            }
        }
        *bp += 768;
    }
    true
}

fn pack_kl_ctx_map(map: &[u8; 256], nctx: usize, out: &mut Vec<u8>) {
    if nctx <= 16 {
        for pair in map.chunks_exact(2) {
            out.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
        }
    } else {
        for q in map.chunks_exact(4) {
            let v = u32::from(q[0] & 0x3F)
                | (u32::from(q[1] & 0x3F) << 6)
                | (u32::from(q[2] & 0x3F) << 12)
                | (u32::from(q[3] & 0x3F) << 18);
            out.extend_from_slice(&v.to_le_bytes()[..3]);
        }
    }
}

fn unpack_kl_ctx_map(src: &[u8], bp: &mut usize, nctx: usize, out: &mut [u8; 256]) -> bool {
    if nctx <= 16 {
        if *bp + 128 > src.len() {
            return false;
        }
        let nctx_u8 = nctx as u8;
        for (i, &b) in src[*bp..*bp + 128].iter().enumerate() {
            let lo = b & 0x0F;
            let hi = b >> 4;
            if lo >= nctx_u8 || hi >= nctx_u8 {
                return false;
            }
            out[2 * i] = lo;
            out[2 * i + 1] = hi;
        }
        *bp += 128;
    } else {
        if *bp + 192 > src.len() {
            return false;
        }
        let nctx_u8 = nctx as u8;
        for (g, chunk) in src[*bp..*bp + 192].chunks_exact(3).enumerate() {
            let v = u32::from(chunk[0])
                | (u32::from(chunk[1]) << 8)
                | (u32::from(chunk[2]) << 16);
            for j in 0..4 {
                let c = ((v >> (6 * j)) & 0x3F) as u8;
                if c >= nctx_u8 {
                    return false;
                }
                out[4 * g + j] = c;
            }
        }
        *bp += 192;
    }
    true
}

fn aggregate_map_rows(
    cnt256: &[[u32; 256]; 256],
    prev_tot: &[u32; 256],
    map: &[u8; 256],
    nctx: usize,
    rows: &mut [[u32; 256]; 64],
    row_tots: &mut [u32; 64],
) {
    for r in &mut rows[..nctx] {
        r.fill(0);
    }
    row_tots[..nctx].fill(0);
    for p in 0..256 {
        let tot = prev_tot[p];
        if tot == 0 {
            continue;
        }
        let c = (map[p] as usize).min(nctx - 1);
        row_tots[c] += tot;
        let dst = &mut rows[c];
        let src = &cnt256[p];
        for s in 0..256 {
            dst[s] += src[s];
        }
    }
}

fn score_ctx_rows_loss<const PROB_BITS: u32>(
    rows: &[[u32; 256]],
    totals: &[u32],
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
) -> (f64, f64) {
    let mut sum_b = CTX_STREAM_OVERHEAD;
    let mut sum_loss = 0.0;
    for (c, (row, &tot)) in rows.iter().zip(totals).enumerate() {
        let prev = if prev_pb[c] == PROB_BITS as u8 { Some(&prev_rows[c][..]) } else { None };
        let (b, l) = score_ctx_bytes_loss::<PROB_BITS, true>(row, tot, prev);
        sum_b += b;
        sum_loss += l;
    }
    (sum_b, sum_loss)
}

fn score_map_rows_loss<const PROB_BITS: u32>(
    cnt256: &[[u32; 256]; 256],
    prev_tot: &[u32; 256],
    map: &[u8; 256],
    nctx: usize,
    rows: &mut [[u32; 256]; 64],
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
) -> (f64, f64) {
    let mut row_tots = [0u32; 64];
    aggregate_map_rows(cnt256, prev_tot, map, nctx, rows, &mut row_tots);
    score_ctx_rows_loss::<PROB_BITS>(&rows[..nctx], &row_tots[..nctx], prev_pb, prev_rows)
}

/// Expected size, in 1/4096 bit, of the symbols `counts` tells and of their tables, when every
/// column has its own table of `1 << PROB_BITS` units.
fn score_columns<const PROB_BITS: u32, const K: usize>(counts: &[[u32; K]; 256]) -> u64 {
    /// What a symbol adds to a table, seen on the tables of levels 1 to 3.
    const TABLE_BITS: u32 = 6 * 4096;
    /// `4096 / ln(2)`.
    const NATS: u32 = 5909;
    let mut totals = [0; K];
    for row in counts {
        for (total, &c) in totals.iter_mut().zip(row) {
            *total += c;
        }
    }
    let logs = totals.map(log2_q12);
    let units = totals.map(|total| total >> PROB_BITS);
    let mut size = 0;
    for row in counts {
        if row.iter().all(|&c| c == 0) {
            continue;
        }
        for ((&c, &log), &unit) in row.iter().zip(&logs).zip(&units) {
            // A symbol under one unit takes a whole one, at the expense of the others.
            let bits = (log - log2_q12(c)).min(4096 * PROB_BITS);
            let extra = unit.saturating_sub(c) * NATS + TABLE_BITS;
            size += u64::from(c) * u64::from(bits) + u64::from(if c != 0 { extra } else { 0 });
        }
    }
    size
}

/// How the literals of a block of levels 1 to 4 are coded, with the counts of the tables.
#[allow(clippy::large_enum_variant)] // One at a time, on the stack.
enum LitPlan {
    /// Mode 0: one table for all, of 12 bits with `high_prec` and of 11 without.
    Order0 { counts: [u32; 256], high_prec: bool },
    /// Mode 7, the quartered class coder, with 8 classes: the context of a literal is the class
    /// of the literal before it in the literal stream, not of the byte before it in the block, so
    /// that the decoder gets all the literals in one pass ahead of the sequences, as in mode 0.
    Classes([[u32; 256]; 8]),
}

/// Chooses between modes 0 and 7 for `lits`. Returns the plan and the bytes it should take.
// Mode 7 with 4 classes too: under 0.01 % smaller at levels 1 to 3 on Silesia, enwik8 and 188
// other files.
fn plan_literals(lits: &[u8]) -> (LitPlan, usize) {
    let by_class = (lits.len() >= FAST_CLASS_MIN_LITS).then(|| rans4q_class8_counts(lits));
    let counts = match &by_class {
        Some(rows) => rows.map(|row| row.iter().sum()),
        None => byte_counts(lits),
    };
    let columns = counts.map(|c| [c]);
    // The larger tables and mode 7 take longer to decode: they are for literals they make 1/64
    // smaller.
    let mut size = score_columns::<11, 1>(&columns);
    let size12 = score_columns::<12, 1>(&columns);
    let high_prec = size12 < size - size / 64;
    if high_prec {
        size = size12;
    }
    let mut plan = LitPlan::Order0 { counts, high_prec };
    if let Some(by_class) = by_class {
        let classes = score_columns::<10, 8>(&by_class);
        if classes < size - size / 64 {
            let row = |class: usize| core::array::from_fn(|s| by_class[s][class]);
            plan = LitPlan::Classes(core::array::from_fn(row));
            size = classes;
        }
    }
    (plan, (size >> 15) as usize)
}

#[derive(Clone, Copy, PartialEq)]
enum LitKind {
    Order0Raw,
    Order0Sub,
    TopKRaw(u8),
    TopKSub(u8),
    PosSub(u8),
    Pos4Raw,
    ClassShift(u8),
    KlStickyRaw(u8),
    KlStickySub(u8),
    KlFreshRaw(u8, u8),
    KlFreshSub(u8, u8),
    KlO2StickyRaw(u8),
    KlO2FreshRaw(u8, u8),
}

impl LitKind {
    fn wire_mode(self) -> u8 {
        match self {
            Self::Order0Raw => 0,
            Self::Order0Sub => 1,
            Self::TopKRaw(_)
            | Self::KlStickyRaw(_)
            | Self::KlFreshRaw(_, _)
            | Self::KlO2StickyRaw(_)
            | Self::KlO2FreshRaw(_, _) => 2,
            Self::TopKSub(_) | Self::KlStickySub(_) | Self::KlFreshSub(_, _) => 3,
            Self::PosSub(_) => 4,
            Self::Pos4Raw => 5,
            Self::ClassShift(_) => 6,
        }
    }

    fn sub_cfg(self) -> u8 {
        match self {
            Self::PosSub(cfg) => cfg,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct LitCand {
    est: f64,
    kind: LitKind,
    high_prec: bool,
}

/// Candidates to code the literals of a block, in the order they are compared.
#[derive(Clone, Copy)]
struct LitCands {
    list: [LitCand; 36],
    n: usize,
}

impl Default for LitCands {
    fn default() -> Self {
        let none = LitCand { est: f64::INFINITY, kind: LitKind::Order0Raw, high_prec: false };
        Self { list: [none; 36], n: 0 }
    }
}

impl LitCands {
    fn get(&self) -> &[LitCand] {
        &self.list[..self.n]
    }

    fn push(&mut self, cand: LitCand) {
        self.list[self.n] = cand;
        self.n += 1;
    }

    /// Adds the candidates `score_topk_splits` makes for `cuts` of `max_k` rows. `known` has them
    /// all, some under the name of a larger cut that keeps as many rows.
    fn push_cuts(&mut self, known: &[LitCand], max_k: usize, cuts: &[usize]) {
        let mut last = usize::MAX;
        for &cut in cuts {
            let kk = max_k.min(cut);
            if kk == last {
                continue;
            }
            last = kk;
            let same = |c: &&LitCand| match c.kind {
                LitKind::TopKRaw(cut) | LitKind::TopKSub(cut) => max_k.min(usize::from(cut)) == kk,
                _ => false,
            };
            let mut cand = *known.iter().find(same).expect("a cut the price update scored");
            if let LitKind::TopKRaw(c) | LitKind::TopKSub(c) = &mut cand.kind {
                *c = cut as u8;
            }
            self.push(cand);
        }
    }
}

/// What a price update made of the last parse of a block. The emission of this parse chooses from
/// the same candidates, scored against the same tables of the block before.
#[derive(Default)]
struct ParseCosts {
    /// All candidates of the update, whose maps are in `kl_maps` and `kl_o2_maps`.
    lits: LitCands,
    /// Top-K candidates, for every cut the emission may compare.
    topk_raw: LitCands,
    /// The same for sub-literals. Empty where these are too dear for the update to look at.
    topk_sub: LitCands,
    /// The plan for 512 tokens or more, and whether it could take the previous byte.
    toks: Option<(bool, TokPlan)>,
}

/// Cuts of the top-K candidates the emission compares for `n_lits` literals.
const fn raw_cuts(n_lits: usize) -> &'static [usize] {
    if n_lits >= 24576 {
        &[63, 47, 31, 15]
    } else if n_lits >= 8192 {
        &[31, 15]
    } else {
        &[15]
    }
}

/// The same for sub-literals.
const fn sub_cuts(n_lits: usize) -> &'static [usize] {
    if n_lits >= 16384 { &[31, 15] } else { &[15] }
}

#[inline(always)]
fn check_ctx_pb(nctx: usize, high_prec: bool) -> Option<u8> {
    if !high_prec {
        Some(10)
    } else if nctx <= 16 {
        Some(12)
    } else if nctx <= 32 {
        Some(11)
    } else {
        None
    }
}

#[inline(always)]
fn hp_ctx_margin(nctx: usize, target_pb: u8, prev_pb: &[u8; 64]) -> f64 {
    if prev_pb[..nctx].contains(&target_pb) {
        16.0
    } else {
        let n_p10 = prev_pb[..nctx].iter().filter(|&&p| p == 10).count();
        if n_p10 > 0 {
            32.0 + 16.0 * (n_p10 as f64)
        } else {
            24.0 + 4.0 * (nctx as f64)
        }
    }
}

#[inline(always)]
fn score_order0_adaptive(
    cnt: &[u32; 256],
    n_lits: u32,
    hist_pb: u8,
    hist_row: &[u16; 256],
    allow_hp: bool,
) -> (f64, bool) {
    let prev11 = (hist_pb == 11).then_some(&hist_row[..]);
    let (b11, loss11) = score_ctx_bytes_loss::<11, false>(cnt, n_lits, prev11);
    let base_est = b11 + 20.0;
    if allow_hp && loss11 >= 16.0 {
        let prev12 = (hist_pb == 12).then_some(&hist_row[..]);
        let (b12, loss12) = score_ctx_bytes_loss::<12, false>(cnt, n_lits, prev12);
        let hp_est = b12 + 20.0;
        let net_gain = (base_est + loss11) - (hp_est + loss12);
        let margin = if hist_pb == 11 { 24.0 } else { 8.0 };
        if net_gain > margin {
            return (base_est - net_gain, true);
        }
    }
    (base_est, false)
}

#[inline(always)]
fn select_hp_cand(
    nctx: usize,
    base_est: f64,
    base_loss: f64,
    allow_hp: bool,
    prev_pb: &[u8; 64],
    eval_hp: impl FnOnce(u8) -> (f64, f64),
) -> (f64, bool) {
    if allow_hp && nctx <= 32 && base_loss >= 32.0 {
        let target_pb = if nctx <= 16 { 12u8 } else { 11u8 };
        let (hp_est, hp_loss) = eval_hp(target_pb);
        let net_gain = (base_est + base_loss) - (hp_est + hp_loss);
        if net_gain > hp_ctx_margin(nctx, target_pb, prev_pb) {
            return (base_est - net_gain, true);
        }
    }
    (base_est, false)
}

/// Scores an `nctx_hi`-row (32 or 64) `pos_sub` histogram already populated in `rows[..nctx_hi]`
/// / `tots[..nctx_hi]` for `cfgs = [cfg_hi, cfg_lo]`, folding `nctx_hi -> nctx_hi / 2` in place.
#[allow(clippy::too_many_arguments)]
fn score_pos_sub_pair(
    rows: &mut [[u32; 256]; 64],
    tots: &mut [u32; 64],
    nctx_hi: usize,
    cfgs: [u8; 2],
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
    allow_hp: bool,
    cands: &mut [LitCand],
    ncands: &mut usize,
) {
    let (base_hi, loss_hi) =
        score_ctx_rows_loss::<10>(&rows[..nctx_hi], &tots[..nctx_hi], prev_pb, prev_rows);
    let (est_hi, hp_hi) = select_hp_cand(nctx_hi, base_hi, loss_hi, allow_hp, prev_pb, |_| {
        score_ctx_rows_loss::<11>(&rows[..nctx_hi], &tots[..nctx_hi], prev_pb, prev_rows)
    });
    cands[*ncands] = LitCand { est: est_hi, kind: LitKind::PosSub(cfgs[0]), high_prec: hp_hi };
    *ncands += 1;

    let nctx_lo = nctx_hi >> 1;
    for c in 0..nctx_lo {
        tots[c] = tots[2 * c] + tots[2 * c + 1];
        let lo = rows[2 * c];
        let hi = rows[2 * c + 1];
        for (dst, (a, b)) in rows[c].iter_mut().zip(lo.iter().zip(&hi)) {
            *dst = a + b;
        }
    }
    let (base_lo, loss_lo) =
        score_ctx_rows_loss::<10>(&rows[..nctx_lo], &tots[..nctx_lo], prev_pb, prev_rows);
    let (est_lo, hp_lo) =
        select_hp_cand(nctx_lo, base_lo, loss_lo, allow_hp, prev_pb, |pb| match pb {
            12 => score_ctx_rows_loss::<12>(&rows[..nctx_lo], &tots[..nctx_lo], prev_pb, prev_rows),
            _ => score_ctx_rows_loss::<11>(&rows[..nctx_lo], &tots[..nctx_lo], prev_pb, prev_rows),
        });
    cands[*ncands] = LitCand { est: est_lo, kind: LitKind::PosSub(cfgs[1]), high_prec: hp_lo };
    *ncands += 1;
}

/// Scores top-K prefix splits for mode 2 (`k63`) or mode 3 (`k31`) directly from `cnt256`.
#[allow(clippy::too_many_arguments)]
fn score_topk_splits(
    cnt256: &[[u32; 256]; 256],
    prev_cnt: &[u32; 256],
    map: &[u8; 256],
    list: &[u8; 64],
    max_k: usize,
    cuts: &[usize],
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
    is_sub: bool,
    allow_hp: bool,
    cands: &mut [LitCand],
    ncands: &mut usize,
) {
    let mut pref10 = [0.0f64; 64];
    let mut loss10 = [0.0f64; 64];
    for c in 0..max_k {
        let p = list[c] as usize;
        let prev10 = if prev_pb[c] == 10 { Some(&prev_rows[c][..]) } else { None };
        let (b, l) = score_ctx_bytes_loss::<10, true>(&cnt256[p], prev_cnt[p], prev10);
        pref10[c + 1] = pref10[c] + b;
        loss10[c + 1] = loss10[c] + l;
    }
    let mut pref11 = [0.0f64; 32];
    let mut larr11 = [0.0f64; 32];
    let mut pref12 = [0.0f64; 16];
    let mut larr12 = [0.0f64; 16];
    let mut built_pref11 = false;
    let mut built_pref12 = false;

    let mut fb = [0u32; 256];
    let mut fb_tot = 0u32;
    let max_u8 = max_k as u8;
    for p in 0..256 {
        let tot = prev_cnt[p];
        if tot != 0 && map[p] >= max_u8 {
            fb_tot += tot;
            let row = &cnt256[p];
            for s in 0..256 {
                fb[s] += row[s];
            }
        }
    }

    let mut cur_hi = max_k;
    let mut last_kk = usize::MAX;
    for &cut in cuts {
        let kk = max_k.min(cut);
        for c in kk..cur_hi {
            let p = list[c] as usize;
            fb_tot += prev_cnt[p];
            let row = &cnt256[p];
            for s in 0..256 {
                fb[s] += row[s];
            }
        }
        cur_hi = cur_hi.min(kk);
        if kk == last_kk {
            continue;
        }
        last_kk = kk;
        let prev10 = if prev_pb[kk] == 10 { Some(&prev_rows[kk][..]) } else { None };
        let (fb_b, fb_l) = score_ctx_bytes_loss::<10, true>(&fb, fb_tot, prev10);
        let base_est = pref10[kk] + fb_b + 13.0 + (kk as f64);
        let base_loss = loss10[kk] + fb_l;
        let kind = if is_sub {
            LitKind::TopKSub(cut as u8)
        } else {
            LitKind::TopKRaw(cut as u8)
        };
        let (est, high_prec) =
            select_hp_cand(kk + 1, base_est, base_loss, allow_hp, prev_pb, |pb| {
                if pb == 12 {
                    if !built_pref12 {
                        for c in 0..max_k.min(15) {
                            let p = list[c] as usize;
                            let prev12 =
                                if prev_pb[c] == 12 { Some(&prev_rows[c][..]) } else { None };
                            let (b, l) =
                                score_ctx_bytes_loss::<12, true>(&cnt256[p], prev_cnt[p], prev12);
                            pref12[c + 1] = pref12[c] + b;
                            larr12[c + 1] = larr12[c] + l;
                        }
                        built_pref12 = true;
                    }
                    let p12 = if prev_pb[kk] == 12 { Some(&prev_rows[kk][..]) } else { None };
                    let (fb_b12, fb_l12) = score_ctx_bytes_loss::<12, true>(&fb, fb_tot, p12);
                    (pref12[kk] + fb_b12 + 13.0 + (kk as f64), larr12[kk] + fb_l12)
                } else {
                    if !built_pref11 {
                        for c in 0..max_k.min(31) {
                            let p = list[c] as usize;
                            let prev11 =
                                if prev_pb[c] == 11 { Some(&prev_rows[c][..]) } else { None };
                            let (b, l) =
                                score_ctx_bytes_loss::<11, true>(&cnt256[p], prev_cnt[p], prev11);
                            pref11[c + 1] = pref11[c] + b;
                            larr11[c + 1] = larr11[c] + l;
                        }
                        built_pref11 = true;
                    }
                    let p11 = if prev_pb[kk] == 11 { Some(&prev_rows[kk][..]) } else { None };
                    let (fb_b11, fb_l11) = score_ctx_bytes_loss::<11, true>(&fb, fb_tot, p11);
                    (pref11[kk] + fb_b11 + 13.0 + (kk as f64), larr11[kk] + fb_l11)
                }
            });
        cands[*ncands] = LitCand { est, kind, high_prec };
        *ncands += 1;
    }
}

/// Scores pre-grouped `mode 3` top-K rows stored in `rows[..=max_k]`.
#[allow(clippy::too_many_arguments)]
fn score_topk_sub_grouped(
    rows: &[[u32; 256]],
    prev_cnt: &[u32; 256],
    list: &[u8; 64],
    max_k: usize,
    n_lits: u32,
    cuts: &[usize],
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
    allow_hp: bool,
    cands: &mut [LitCand],
    ncands: &mut usize,
) {
    let mut pref10 = [0.0f64; 32];
    let mut loss10 = [0.0f64; 32];
    let mut top_tot = 0u32;
    for c in 0..max_k {
        let tot = prev_cnt[list[c] as usize];
        top_tot += tot;
        let prev10 = if prev_pb[c] == 10 { Some(&prev_rows[c][..]) } else { None };
        let (b, l) = score_ctx_bytes_loss::<10, true>(&rows[c], tot, prev10);
        pref10[c + 1] = pref10[c] + b;
        loss10[c + 1] = loss10[c] + l;
    }
    let mut pref11 = [0.0f64; 32];
    let mut larr11 = [0.0f64; 32];
    let mut pref12 = [0.0f64; 16];
    let mut larr12 = [0.0f64; 16];
    let mut built_pref11 = false;
    let mut built_pref12 = false;

    let mut fb = rows[max_k];
    let mut fb_tot = n_lits - top_tot;

    let mut cur_hi = max_k;
    let mut last_kk = usize::MAX;
    for &cut in cuts {
        let kk = max_k.min(cut);
        for c in kk..cur_hi {
            fb_tot += prev_cnt[list[c] as usize];
            let row = &rows[c];
            for s in 0..256 {
                fb[s] += row[s];
            }
        }
        cur_hi = cur_hi.min(kk);
        if kk == last_kk {
            continue;
        }
        last_kk = kk;
        let prev10 = if prev_pb[kk] == 10 { Some(&prev_rows[kk][..]) } else { None };
        let (fb_b, fb_l) = score_ctx_bytes_loss::<10, true>(&fb, fb_tot, prev10);
        let base_est = pref10[kk] + fb_b + 13.0 + (kk as f64);
        let base_loss = loss10[kk] + fb_l;
        let kind = LitKind::TopKSub(cut as u8);
        let (est, high_prec) =
            select_hp_cand(kk + 1, base_est, base_loss, allow_hp, prev_pb, |pb| {
                if pb == 12 {
                    if !built_pref12 {
                        for c in 0..max_k.min(15) {
                            let tot = prev_cnt[list[c] as usize];
                            let prev12 =
                                if prev_pb[c] == 12 { Some(&prev_rows[c][..]) } else { None };
                            let (b, l) = score_ctx_bytes_loss::<12, true>(&rows[c], tot, prev12);
                            pref12[c + 1] = pref12[c] + b;
                            larr12[c + 1] = larr12[c] + l;
                        }
                        built_pref12 = true;
                    }
                    let p12 = if prev_pb[kk] == 12 { Some(&prev_rows[kk][..]) } else { None };
                    let (fb_b12, fb_l12) = score_ctx_bytes_loss::<12, true>(&fb, fb_tot, p12);
                    (pref12[kk] + fb_b12 + 13.0 + (kk as f64), larr12[kk] + fb_l12)
                } else {
                    if !built_pref11 {
                        for c in 0..max_k {
                            let tot = prev_cnt[list[c] as usize];
                            let prev11 =
                                if prev_pb[c] == 11 { Some(&prev_rows[c][..]) } else { None };
                            let (b, l) = score_ctx_bytes_loss::<11, true>(&rows[c], tot, prev11);
                            pref11[c + 1] = pref11[c] + b;
                            larr11[c + 1] = larr11[c] + l;
                        }
                        built_pref11 = true;
                    }
                    let p11 = if prev_pb[kk] == 11 { Some(&prev_rows[kk][..]) } else { None };
                    let (fb_b11, fb_l11) = score_ctx_bytes_loss::<11, true>(&fb, fb_tot, p11);
                    (pref11[kk] + fb_b11 + 13.0 + (kk as f64), larr11[kk] + fb_l11)
                }
            });
        cands[*ncands] = LitCand { est, kind, high_prec };
        *ncands += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_ctx_adaptive(
    syms: &[u8],
    ctxs: &[u8],
    nctx: usize,
    high_prec: bool,
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
    ctx_scratch: &mut Rans2CtxScratch,
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
    next_pb: &mut [u8; 64],
    next_rows: &mut [[u16; 256]; 64],
) {
    let pb = check_ctx_pb(nctx, high_prec).expect("invalid high_prec nctx");
    let prev = Some((prev_pb, prev_rows));
    let next = Some((next_pb, next_rows));
    match pb {
        10 => rans::encode_ctx::<10, true>(syms, ctxs, nctx, out, scratch_u16, ctx_scratch, prev, next),
        11 => rans::encode_ctx::<11, false>(syms, ctxs, nctx, out, scratch_u16, ctx_scratch, prev, next),
        12 => rans::encode_ctx::<12, false>(syms, ctxs, nctx, out, scratch_u16, ctx_scratch, prev, next),
        _ => unreachable!(),
    }
}

#[inline]
fn encode_lit01_adaptive(
    syms: &[u8],
    counts: &[u32; 256],
    effort: TableEffort,
    high_prec: bool,
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
    hist_pb: u8,
    hist_row: &[u16; 256],
    next_pb: &mut u8,
    next_row: &mut [u16; 256],
) {
    let target_pb: u8 = if high_prec { 12 } else { 11 };
    let prev0 = (hist_pb == target_pb).then_some(&hist_row[..]);
    let mut upd = false;
    let next = Some((&mut upd, &mut next_row[..]));
    if high_prec {
        rans4_encode_counted::<12>(syms, counts, effort, out, scratch_u16, prev0, next);
    } else {
        rans4_encode_counted::<11>(syms, counts, effort, out, scratch_u16, prev0, next);
    }
    if upd {
        *next_pb = target_pb;
    }
}

/// Sorts active order-2 states by descending count, breaking ties by state index.
#[inline(never)]
fn sort_o2_by_count(active: &mut [u16], o2_tot: &[u32; 1024]) {
    active.sort_unstable_by(|&a, &b| {
        o2_tot[b as usize].cmp(&o2_tot[a as usize]).then(a.cmp(&b))
    });
}

/// Evaluates Order-2 clustered raw literal candidates (`0xC1` sticky and `0xC2..=0xC4` fresh
/// 16/32/64 clusters over `(PREV2_CLS4[prev2], prev1)`). Projects the 1024 Order-2 states onto
/// the existing 256-row `hs.cnt256` scratch (top-255 states get dedicated rows; rare states
/// inherit their `prev1` sibling or fallback row 255) so zero extra heap is allocated.
#[allow(clippy::too_many_arguments)]
fn eval_o2_lit_cands(
    lits: &[u8],
    lit_prev: &[u8],
    lit_pos4: &[u8],
    max_iters: usize,
    allow_hp: bool,
    hist: &TableHistory,
    hs: &mut LitModeHistScratch,
    cands: &mut [LitCand],
    ncands: &mut usize,
) {
    let n_lits = lits.len();
    // 1. Sticky O2 reuse (`0xC1`, 1 header byte, 0 map bytes).
    if hist.lit_o2_map_valid && matches!(hist.lit_o2_map_nctx, 16 | 32 | 64) {
        let hn = usize::from(hist.lit_o2_map_nctx);
        for row in &mut hs.rows64[..hn] {
            row.fill(0);
        }
        let mut tots = [0u32; 64];
        for ((&c, &prev), &p4) in lits.iter().zip(lit_prev).zip(lit_pos4) {
            let st = (((p4 >> 2) as usize) << 8) | (prev as usize);
            let cls = hist.lit_o2_map[st] as usize;
            hs.rows64[cls][c as usize] += 1;
            tots[cls] += 1;
        }
        let (b10, loss10) =
            score_ctx_rows_loss::<10>(&hs.rows64[..hn], &tots[..hn], &hist.lit_ctx_pb, &hist.lit_ctx);
        let (est_st, hp_st) = select_hp_cand(hn, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
            12 => score_ctx_rows_loss::<12>(
                &hs.rows64[..hn],
                &tots[..hn],
                &hist.lit_ctx_pb,
                &hist.lit_ctx,
            ),
            _ => score_ctx_rows_loss::<11>(
                &hs.rows64[..hn],
                &tots[..hn],
                &hist.lit_ctx_pb,
                &hist.lit_ctx,
            ),
        });
        cands[*ncands] = LitCand {
            est: est_st + 1.0,
            kind: LitKind::KlO2StickyRaw(hn as u8),
            high_prec: hp_st,
        };
        *ncands += 1;
    }

    // 2. Fresh top-256 projected O2 KL clustering (16/32/64 clusters).
    let mut o2_tot = [0u32; 1024];
    for (&prev, &p4) in lit_prev.iter().zip(lit_pos4) {
        let st = (((p4 >> 2) as usize) << 8) | (prev as usize);
        o2_tot[st] += 1;
    }
    let mut best_p1_st = [0u16; 256];
    let mut best_p1_cnt = [0u32; 256];
    let mut active_o2 = [0u16; 1024];
    let mut n_act_o2 = 0usize;
    for st in 0..1024usize {
        let cnt = o2_tot[st];
        if cnt != 0 {
            active_o2[n_act_o2] = st as u16;
            n_act_o2 += 1;
            let p1 = st & 0xFF;
            if cnt > best_p1_cnt[p1] {
                best_p1_cnt[p1] = cnt;
                best_p1_st[p1] = st as u16;
            }
        }
    }
    if n_act_o2 <= 16 {
        return;
    }
    sort_o2_by_count(&mut active_o2[..n_act_o2], &o2_tot);
    let n_direct = if n_act_o2 <= 256 { n_act_o2 } else { 255 };
    let mut state_slot = [u8::MAX; 1024];
    let mut slot_rep = [0u16; 256];
    for slot in 0..n_direct {
        let st = active_o2[slot];
        state_slot[st as usize] = slot as u8;
        slot_rep[slot] = st;
    }
    let mut used_fallback = false;
    for &st_u16 in &active_o2[n_direct..n_act_o2] {
        let st = st_u16 as usize;
        let sib = best_p1_st[st & 0xFF] as usize;
        let s_slot = state_slot[sib];
        if s_slot != u8::MAX {
            state_slot[st] = s_slot;
        } else {
            state_slot[st] = 255;
            if !used_fallback {
                slot_rep[255] = st_u16;
                used_fallback = true;
            }
        }
    }

    let mut slot_tot = [0u32; 256];
    for &st_u16 in &active_o2[..n_act_o2] {
        let st = st_u16 as usize;
        slot_tot[state_slot[st] as usize] += o2_tot[st];
    }
    hs.clear_cnt256_active(&slot_tot);
    for ((&c, &prev), &p4) in lits.iter().zip(lit_prev).zip(lit_pos4) {
        let st = (((p4 >> 2) as usize) << 8) | (prev as usize);
        hs.cnt256[state_slot[st] as usize][c as usize] += 1;
    }

    let mut nz_off = [0u32; 257];
    let mut order = [0usize; 256];
    let n_act = prepare_kl_rows(
        &hs.cnt256,
        &slot_tot,
        &mut hs.kl_nz_sym,
        &mut nz_off,
        &mut order,
    );

    let specs: &[(usize, u8, usize, f64)] = &[
        (16usize, 0u8, 16384usize, 513.0f64),
        (32usize, 1u8, 16384usize, 769.0f64),
        (64usize, 2u8, 32768usize, 769.0f64),
    ];
    for &(k, map_idx, min_lits, map_bytes) in specs {
        if n_lits < min_lits || n_act <= k {
            continue;
        }
        let mut warm_buf = [0u8; 256];
        let warm = if hist.lit_o2_map_valid && usize::from(hist.lit_o2_map_nctx) == k {
            for slot in 0..256 {
                warm_buf[slot] = hist.lit_o2_map[slot_rep[slot] as usize];
            }
            Some(&warm_buf)
        } else {
            None
        };
        let mut slot_map = [0u8; 256];
        kl_means_prepared(
            &hs.cnt256,
            &slot_tot,
            &order[..n_act],
            &hs.kl_nz_sym,
            &nz_off,
            k,
            max_iters,
            warm,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            &mut hs.rows64,
            &mut hs.kl_work,
            &mut slot_map,
        );
        let (b10, loss10) = score_map_rows_loss::<10>(
            &hs.cnt256,
            &slot_tot,
            &slot_map,
            k,
            &mut hs.rows64,
            &hist.lit_ctx_pb,
            &hist.lit_ctx,
        );
        let (est_kl, hp_kl) =
            select_hp_cand(k, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
                12 => score_map_rows_loss::<12>(
                    &hs.cnt256,
                    &slot_tot,
                    &slot_map,
                    k,
                    &mut hs.rows64,
                    &hist.lit_ctx_pb,
                    &hist.lit_ctx,
                ),
                _ => score_map_rows_loss::<11>(
                    &hs.cnt256,
                    &slot_tot,
                    &slot_map,
                    k,
                    &mut hs.rows64,
                    &hist.lit_ctx_pb,
                    &hist.lit_ctx,
                ),
            });
        // Expand 256-slot map to full 1024-entry O2 map; unseen states inherit their `prev1` sibling.
        let o2_out = &mut hs.kl_o2_maps[map_idx as usize];
        for st in 0..1024usize {
            let sl = state_slot[st];
            o2_out[st] = if sl != u8::MAX {
                slot_map[sl as usize]
            } else {
                let sib = best_p1_st[st & 0xFF] as usize;
                let s_sl = state_slot[sib];
                if s_sl != u8::MAX {
                    slot_map[s_sl as usize]
                } else {
                    0
                }
            };
        }
        cands[*ncands] = LitCand {
            est: est_kl + map_bytes,
            kind: LitKind::KlO2FreshRaw(k as u8, map_idx),
            high_prec: hp_kl,
        };
        *ncands += 1;
    }
}

/// Scores the `pos_sub` candidates.
#[allow(clippy::too_many_arguments)]
fn score_pos_sub_lits(
    lits_sub: &[u8],
    lit_prev: &[u8],
    lit_pos4: &[u8],
    rows64: &mut [[u32; 256]; 64],
    hist: &TableHistory,
    allow_hp: bool,
    cands: &mut [LitCand],
    ncands: &mut usize,
) {
    // pos4_sub pair: cfg 1 (32) -> fold 0 (16).
    for row in &mut rows64[..32] {
        row.fill(0);
    }
    let mut tots = [0u32; 64];
    for ((&d, &prev), &p4) in lits_sub.iter().zip(lit_prev).zip(lit_pos4) {
        let ctx = (((p4 & 3) as usize) << 3) | ((prev as usize) >> 5);
        rows64[ctx][d as usize] += 1;
        tots[ctx] += 1;
    }
    score_pos_sub_pair(
        rows64,
        &mut tots,
        32,
        [1, 0],
        &hist.lit_ctx_pb,
        &hist.lit_ctx,
        allow_hp,
        cands,
        ncands,
    );
    // pos2_sub pair: cfg 3 (64) -> fold 2 (32).
    for row in rows64.iter_mut() {
        row.fill(0);
    }
    tots.fill(0);
    for ((&d, &prev), &p4) in lits_sub.iter().zip(lit_prev).zip(lit_pos4) {
        let ctx = (((p4 & 1) as usize) << 5) | ((prev as usize) >> 3);
        rows64[ctx][d as usize] += 1;
        tots[ctx] += 1;
    }
    score_pos_sub_pair(
        rows64,
        &mut tots,
        64,
        [3, 2],
        &hist.lit_ctx_pb,
        &hist.lit_ctx,
        allow_hp,
        cands,
        ncands,
    );
}

/// Whether the `pos_sub` candidates are worth a look after `cands`, whose first two are the
/// order-0 ones.
fn want_pos_sub(cands: &[LitCand], n_lits: usize) -> bool {
    let nl_f = n_lits as f64;
    let (b0, b1) = (cands[0].est, cands[1].est);
    let best_raw = cands
        .iter()
        .filter(|c| {
            !matches!(
                c.kind,
                LitKind::Order0Sub
                    | LitKind::TopKSub(_)
                    | LitKind::KlStickySub(_)
                    | LitKind::KlFreshSub(_, _)
            )
        })
        .map(|c| c.est)
        .fold(f64::INFINITY, f64::min);
    b1 <= best_raw + nl_f * 0.12 && b1 <= b0 + nl_f * 0.10
}

/// The candidates of `score_lit_cands`, in its order, for the literals of the parse the last price
/// update counted: most of them from what that update kept.
fn lit_cands_from_update(
    prev_cnt: &[u32; 256],
    k63: usize,
    map32: &[u8; 256],
    list64: &[u8; 64],
    bb: &mut BlockBuffers,
) -> LitCands {
    let n_lits = bb.lits.len();
    let allow_hp = n_lits >= 8192;
    let k31 = k63.min(31);
    let hs = bb.hist_scratch.as_mut().expect("scratch");
    let LitModeHistScratch { rows64, costs, .. } = &mut **hs;
    let known = costs.lits.get();
    let mut out = LitCands::default();
    out.push(known[0]);
    out.push(known[1]);
    if costs.topk_sub.n > 0 {
        out.push_cuts(costs.topk_sub.get(), k31, sub_cuts(n_lits));
    } else {
        for row in &mut rows64[..=k31] {
            row.fill(0);
        }
        for (&d, &prev) in bb.lits_sub.iter().zip(&bb.lit_prev) {
            rows64[usize::from(map32[usize::from(prev)])][usize::from(d)] += 1;
        }
        score_topk_sub_grouped(
            &rows64[..=k31],
            prev_cnt,
            list64,
            k31,
            n_lits as u32,
            sub_cuts(n_lits),
            &bb.hist.lit_ctx_pb,
            &bb.hist.lit_ctx,
            allow_hp,
            &mut out.list,
            &mut out.n,
        );
    }
    out.push_cuts(costs.topk_raw.get(), k63, raw_cuts(n_lits));
    let is_o2 = |c: &LitCand| matches!(c.kind, LitKind::KlO2StickyRaw(_) | LitKind::KlO2FreshRaw(_, _));
    let is_pos_sub = |c: &LitCand| matches!(c.kind, LitKind::PosSub(_));
    let is_topk = |c: &LitCand| matches!(c.kind, LitKind::TopKRaw(_) | LitKind::TopKSub(_));
    known[2..].iter().filter(|c| !is_o2(c) && !is_pos_sub(c) && !is_topk(c)).for_each(|&c| out.push(c));
    // The update compared fewer top-K cuts: now and then only one of the two wants `pos_sub`.
    if want_pos_sub(out.get(), n_lits) {
        if known.iter().any(is_pos_sub) {
            known.iter().filter(|c| is_pos_sub(c)).for_each(|&c| out.push(c));
        } else {
            score_pos_sub_lits(
                &bb.lits_sub, &bb.lit_prev, &bb.lit_pos4, rows64, &bb.hist, allow_hp, &mut out.list, &mut out.n,
            );
        }
    }
    known.iter().filter(|c| is_o2(c)).for_each(|&c| out.push(c));
    out
}

/// Scores every candidate for `bb.lits` from histograms of them.
fn score_lit_cands(
    lit_effort: u8,
    prev_cnt: &[u32; 256],
    k63: usize,
    map64: &[u8; 256],
    map32: &[u8; 256],
    list64: &[u8; 64],
    bb: &mut BlockBuffers,
) -> LitCands {
    let n_lits = bb.lits.len();
    let allow_hp_o0 = n_lits >= 4096;
    let allow_hp = n_lits >= 8192;
    let k31 = k63.min(31);
    let hs = bb.hist_scratch.get_or_insert_with(LitModeHistScratch::new);
    hs.clear_p4_counts();
    hs.clear_cnt256_active(prev_cnt);
    for row in &mut hs.rows64[..=k31] {
        row.fill(0);
    }

    let mut cnt_o0 = [0u32; 256];
    let mut cnt_sub = [0u32; 256];
    let mut tot_p4raw = [0u32; 32];

    let lit_rows = bb
        .lits
        .iter()
        .zip(&bb.lits_sub)
        .zip(bb.lit_prev.iter().zip(&bb.lit_pos4));
    for ((&c, &d), (&prev, &p4)) in lit_rows {
        let (c, d, prev, p4) = (c as usize, d as usize, prev as usize, (p4 & 3) as usize);
        cnt_o0[c] += 1;
        cnt_sub[d] += 1;
        hs.cnt256[prev][c] += 1;
        hs.rows64[map32[prev] as usize][d] += 1;
        let p4r = (p4 << 3) | (prev >> 5);
        hs.cnt_p4raw[p4r][c] += 1;
        tot_p4raw[p4r] += 1;
    }

    let LitCands { list: mut cands, n: mut ncands } = LitCands::default();

    let (b0, hp0) = score_order0_adaptive(
        &cnt_o0,
        n_lits as u32,
        bb.hist.lit01_pb,
        &bb.hist.lit01,
        allow_hp_o0,
    );
    let (b1, hp1) = score_order0_adaptive(
        &cnt_sub,
        n_lits as u32,
        bb.hist.lit01_pb,
        &bb.hist.lit01,
        allow_hp_o0,
    );
    cands[ncands] = LitCand { est: b0, kind: LitKind::Order0Raw, high_prec: hp0 };
    ncands += 1;
    cands[ncands] = LitCand { est: b1, kind: LitKind::Order0Sub, high_prec: hp1 };
    ncands += 1;

    score_topk_sub_grouped(
        &hs.rows64[..=k31],
        prev_cnt,
        list64,
        k31,
        n_lits as u32,
        sub_cuts(n_lits),
        &bb.hist.lit_ctx_pb,
        &bb.hist.lit_ctx,
        allow_hp,
        &mut cands,
        &mut ncands,
    );

    score_topk_splits(
        &hs.cnt256,
        prev_cnt,
        map64,
        list64,
        k63,
        raw_cuts(n_lits),
        &bb.hist.lit_ctx_pb,
        &bb.hist.lit_ctx,
        false,
        allow_hp,
        &mut cands,
        &mut ncands,
    );

    let (b_p4, loss_p4) =
        score_ctx_rows_loss::<10>(&hs.cnt_p4raw, &tot_p4raw, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx);
    let (est_p4, hp_p4) =
        select_hp_cand(32, b_p4, loss_p4, allow_hp, &bb.hist.lit_ctx_pb, |_| {
            score_ctx_rows_loss::<11>(
                &hs.cnt_p4raw,
                &tot_p4raw,
                &bb.hist.lit_ctx_pb,
                &bb.hist.lit_ctx,
            )
        });
    cands[ncands] = LitCand { est: est_p4, kind: LitKind::Pos4Raw, high_prec: hp_p4 };
    ncands += 1;

    // Mode 6 (raw, class of prev >> shift): fold cnt256 into hs.rows64 for shift 2..=5.
    for c in 0..64 {
        let mut row = [0u32; 256];
        for p in c * 4..(c + 1) * 4 {
            if prev_cnt[p] == 0 {
                continue;
            }
            let src = &hs.cnt256[p];
            for s in 0..256 {
                row[s] += src[s];
            }
        }
        hs.rows64[c] = row;
    }
    for shift in 2..=5u8 {
        let classes = 256usize >> shift;
        if shift > 2 {
            for c in 0..classes {
                let lo = hs.rows64[2 * c];
                let hi = hs.rows64[2 * c + 1];
                for (dst, (a, b)) in hs.rows64[c].iter_mut().zip(lo.iter().zip(&hi)) {
                    *dst = a + b;
                }
            }
        }
        let (b10, loss10) = class_bytes_loss::<10>(
            &hs.rows64[..classes],
            &bb.hist.lit_ctx_pb,
            &bb.hist.lit_ctx,
        );
        let (est_cls, hp_cls) = select_hp_cand(
            classes,
            b10,
            loss10,
            allow_hp,
            &bb.hist.lit_ctx_pb,
            |pb| match pb {
                12 => class_bytes_loss::<12>(
                    &hs.rows64[..classes],
                    &bb.hist.lit_ctx_pb,
                    &bb.hist.lit_ctx,
                ),
                _ => class_bytes_loss::<11>(
                    &hs.rows64[..classes],
                    &bb.hist.lit_ctx_pb,
                    &bb.hist.lit_ctx,
                ),
            },
        );
        cands[ncands] = LitCand {
            est: CTX_STREAM_OVERHEAD + est_cls,
            kind: LitKind::ClassShift(shift),
            high_prec: hp_cls,
        };
        ncands += 1;
    }

    // KL-means sticky reuse + fresh clustering candidates (raw first, then sub).
    let nl_f = n_lits as f64;
    let max_iters = if lit_effort <= 1 { 5usize } else { 6usize };
    if bb.hist.lit_map_valid {
        let hn = usize::from(bb.hist.lit_map_nctx);
        if (2..=64).contains(&hn) {
            let (b10, loss10) = score_map_rows_loss::<10>(
                &hs.cnt256,
                prev_cnt,
                &bb.hist.lit_map,
                hn,
                &mut hs.rows64,
                &bb.hist.lit_ctx_pb,
                &bb.hist.lit_ctx,
            );
            let (est_st, hp_st) =
                select_hp_cand(hn, b10, loss10, allow_hp, &bb.hist.lit_ctx_pb, |pb| match pb {
                    12 => score_map_rows_loss::<12>(&hs.cnt256, prev_cnt, &bb.hist.lit_map, hn, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx),
                    _ => score_map_rows_loss::<11>(&hs.cnt256, prev_cnt, &bb.hist.lit_map, hn, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx),
                });
            cands[ncands] =
                LitCand { est: est_st + 1.0, kind: LitKind::KlStickyRaw(hn as u8), high_prec: hp_st };
            ncands += 1;
        }
    }

    let raw_kl_specs: &[(usize, u8, usize, f64)] = if lit_effort <= 1 {
        &[(16usize, 0u8, 4096usize, 128.0f64), (32usize, 1u8, 16384usize, 192.0f64)]
    } else {
        &[
            (16usize, 0u8, 4096usize, 128.0f64),
            (32usize, 1u8, 16384usize, 192.0f64),
            (64usize, 2u8, 65536usize, 192.0f64),
        ]
    };
    if n_lits >= 4096 && b0 <= b1 + nl_f * 0.05 {
        let mut nz_off = [0u32; 257];
        let mut order = [0usize; 256];
        let n_act = prepare_kl_rows(
            &hs.cnt256,
            prev_cnt,
            &mut hs.kl_nz_sym,
            &mut nz_off,
            &mut order,
        );
        for &(k, map_idx, min_lits, map_bytes) in raw_kl_specs {
            if n_lits >= min_lits && n_act > k {
                let warm = if bb.hist.lit_map_valid && usize::from(bb.hist.lit_map_nctx) == k
                {
                    Some(&bb.hist.lit_map)
                } else {
                    None
                };
                kl_means_prepared(
                    &hs.cnt256,
                    prev_cnt,
                    &order[..n_act],
                    &hs.kl_nz_sym,
                    &nz_off,
                    k,
                    max_iters,
                    warm,
                    Some((&bb.hist.lit_ctx_pb, &bb.hist.lit_ctx)),
                    &mut hs.rows64,
                    &mut hs.kl_work,
                    &mut hs.kl_maps[map_idx as usize],
                );
                let (b10, loss10) = score_map_rows_loss::<10>(
                    &hs.cnt256,
                    prev_cnt,
                    &hs.kl_maps[map_idx as usize],
                    k,
                    &mut hs.rows64,
                    &bb.hist.lit_ctx_pb,
                    &bb.hist.lit_ctx,
                );
                let (est_kl, hp_kl) =
                    select_hp_cand(k, b10, loss10, allow_hp, &bb.hist.lit_ctx_pb, |pb| match pb {
                        12 => score_map_rows_loss::<12>(&hs.cnt256, prev_cnt, &hs.kl_maps[map_idx as usize], k, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx),
                        _ => score_map_rows_loss::<11>(&hs.cnt256, prev_cnt, &hs.kl_maps[map_idx as usize], k, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx),
                    });
                cands[ncands] = LitCand {
                    est: est_kl + map_bytes,
                    kind: LitKind::KlFreshRaw(k as u8, map_idx),
                    high_prec: hp_kl,
                };
                ncands += 1;
            }
        }
    }

    let hn = usize::from(bb.hist.lit_map_nctx);
    let want_sticky_sub =
        bb.hist.lit_map_valid && (2..=32).contains(&hn) && b1 <= b0 + nl_f * 0.15;
    let want_fresh_sub = n_lits >= 4096 && b1 <= b0 + nl_f * 0.05;
    if want_sticky_sub || want_fresh_sub {
        hs.clear_cnt256_active(prev_cnt);
        for (&d, &prev) in bb.lits_sub.iter().zip(&bb.lit_prev) {
            hs.cnt256[prev as usize][d as usize] += 1;
        }
        if want_sticky_sub {
            let (b10, loss10) = score_map_rows_loss::<10>(
                &hs.cnt256,
                prev_cnt,
                &bb.hist.lit_map,
                hn,
                &mut hs.rows64,
                &bb.hist.lit_ctx_pb,
                &bb.hist.lit_ctx,
            );
            let (est_st, hp_st) =
                select_hp_cand(hn, b10, loss10, allow_hp, &bb.hist.lit_ctx_pb, |pb| match pb {
                    12 => score_map_rows_loss::<12>(&hs.cnt256, prev_cnt, &bb.hist.lit_map, hn, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx),
                    _ => score_map_rows_loss::<11>(&hs.cnt256, prev_cnt, &bb.hist.lit_map, hn, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx),
                });
            cands[ncands] =
                LitCand { est: est_st + 1.0, kind: LitKind::KlStickySub(hn as u8), high_prec: hp_st };
            ncands += 1;
        }
        if want_fresh_sub {
            let mut nz_off = [0u32; 257];
            let mut order = [0usize; 256];
            let n_act = prepare_kl_rows(
                &hs.cnt256,
                prev_cnt,
                &mut hs.kl_nz_sym,
                &mut nz_off,
                &mut order,
            );
            for &(k, map_idx, min_lits, map_bytes) in
                &[(8usize, 3u8, 4096usize, 128.0f64), (16usize, 4u8, 16384usize, 128.0f64)]
            {
                if n_lits >= min_lits && n_act > k {
                    let warm =
                        if bb.hist.lit_map_valid && usize::from(bb.hist.lit_map_nctx) == k {
                            Some(&bb.hist.lit_map)
                        } else {
                            None
                        };
                    kl_means_prepared(
                        &hs.cnt256,
                        prev_cnt,
                        &order[..n_act],
                        &hs.kl_nz_sym,
                        &nz_off,
                        k,
                        max_iters,
                        warm,
                        Some((&bb.hist.lit_ctx_pb, &bb.hist.lit_ctx)),
                        &mut hs.rows64,
                        &mut hs.kl_work,
                        &mut hs.kl_maps[map_idx as usize],
                    );
                    let (b10, loss10) = score_map_rows_loss::<10>(
                        &hs.cnt256,
                        prev_cnt,
                        &hs.kl_maps[map_idx as usize],
                        k,
                        &mut hs.rows64,
                        &bb.hist.lit_ctx_pb,
                        &bb.hist.lit_ctx,
                    );
                    let (est_kl, hp_kl) =
                        select_hp_cand(k, b10, loss10, allow_hp, &bb.hist.lit_ctx_pb, |_| {
                            score_map_rows_loss::<12>(&hs.cnt256, prev_cnt, &hs.kl_maps[map_idx as usize], k, &mut hs.rows64, &bb.hist.lit_ctx_pb, &bb.hist.lit_ctx)
                        });
                    cands[ncands] = LitCand {
                        est: est_kl + map_bytes,
                        kind: LitKind::KlFreshSub(k as u8, map_idx),
                        high_prec: hp_kl,
                    };
                    ncands += 1;
                }
            }
        }
    }
    if want_pos_sub(&cands[..ncands], n_lits) {
        score_pos_sub_lits(
            &bb.lits_sub, &bb.lit_prev, &bb.lit_pos4, &mut hs.rows64, &bb.hist, allow_hp, &mut cands, &mut ncands,
        );
    }
    if lit_effort >= 2 && n_lits >= 16384 && b0 <= b1 + nl_f * 0.05 {
        eval_o2_lit_cands(
            &bb.lits,
            &bb.lit_prev,
            &bb.lit_pos4,
            max_iters,
            allow_hp,
            &bb.hist,
            hs,
            &mut cands,
            &mut ncands,
        );
    }
    debug_assert!(ncands <= cands.len());
    LitCands { list: cands, n: ncands }
}

/// Levels 6..=9 (and mode 1 fallbacks): codes `bb.lits` into one of the `bb.lit_enc` slots and returns
/// `(lit_mode, slot, sub_cfg, high_prec)`. Analytically scores all candidates from histograms
/// (quantized Shannon entropy + exact table bytes + stream overhead) and only runs full rANS
/// encoding on top-1 (if margin > 32 B) or top-2 winners. With `from_update` they are the
/// literals of the parse the last price update counted, which scored them already.
fn encode_literals(
    lit_effort: u8,
    from_update: bool,
    prev_cnt: &[u32; 256],
    bb: &mut BlockBuffers,
) -> (usize, usize, u8, bool) {
    *bb.pending_hist = (*bb.hist).clone();
    let mut best_lit_mode: usize = 0;
    let mut best_lit_slot: usize = 0;
    let mut best_lit_sub_cfg: u8 = 0;
    let mut best_lit_high_prec = false;
    if bb.lits.len() < 64 {
        bb.lit_enc[0].clear();
        encode_lit01_adaptive(
            &bb.lits,
            &byte_counts(&bb.lits),
            TableEffort::Full,
            best_lit_high_prec,
            &mut bb.lit_enc[0],
            &mut bb.rans_scratch,
            bb.hist.lit01_pb,
            &bb.hist.lit01,
            &mut bb.pending_hist.lit01_pb,
            &mut bb.pending_hist.lit01,
        );
    } else {
        let n_lits = bb.lits.len();
        let mut map64 = [0u8; 256];
        let mut list64 = [0u8; 64];
        let k63 = build_prev_ctx_map(prev_cnt, 63, &mut map64, &mut list64);
        let k31 = k63.min(31);
        let map32 = map64.map(|r| r.min(k31 as u8));

        let LitCands { list: cands, n: ncands } = if from_update {
            let cands = lit_cands_from_update(prev_cnt, k63, &map32, &list64, bb);
            if cfg!(debug_assertions) {
                let maps = |bb: &BlockBuffers| bb.hist_scratch.as_ref().map(|hs| (hs.kl_maps, hs.kl_o2_maps));
                let kept = maps(bb);
                let scored = score_lit_cands(lit_effort, prev_cnt, k63, &map64, &map32, &list64, bb);
                assert!(scored.get() == cands.get(), "the price update scored other literals");
                assert!(maps(bb) == kept, "the price update left other maps");
            }
            cands
        } else {
            score_lit_cands(lit_effort, prev_cnt, k63, &map64, &map32, &list64, bb)
        };

        // Find top-2 candidates by analytical byte estimate.
        let mut top0 = 0usize;
        let mut top1 = 1usize;
        if cands[top1].est < cands[top0].est {
            core::mem::swap(&mut top0, &mut top1);
        }
        for idx in 2..ncands {
            if cands[idx].est < cands[top0].est {
                top1 = top0;
                top0 = idx;
            } else if cands[idx].est < cands[top1].est {
                top1 = idx;
            }
        }

        let use_quartered = bb.tokens.is_empty() && n_lits >= FAST_CLASS_MIN_LITS;
        let encode_cand = |cand: LitCand, bb: &mut BlockBuffers, slot: usize| {
            bb.lit_enc[slot].clear();
            if slot != 0 {
                bb.alt_lit_map_valid = bb.hist.lit_map_valid;
                bb.alt_lit_map_nctx = bb.hist.lit_map_nctx;
                bb.alt_lit_map = bb.hist.lit_map;
                bb.alt_lit_o2_map_valid = bb.hist.lit_o2_map_valid;
                bb.alt_lit_o2_map_nctx = bb.hist.lit_o2_map_nctx;
                if bb.hist.lit_o2_map_valid {
                    **bb.alt_lit_o2_map.get_or_insert_with(|| Box::new([0u8; 1024])) =
                        bb.hist.lit_o2_map;
                }
            }
            let hp = cand.high_prec;
            let (is_sub, nctx): (bool, usize) = match cand.kind {
                LitKind::Order0Raw | LitKind::Order0Sub => {
                    let syms = if matches!(cand.kind, LitKind::Order0Sub) {
                        &bb.lits_sub
                    } else {
                        &bb.lits
                    };
                    let (npb, nf) = if slot == 0 {
                        (&mut bb.pending_hist.lit01_pb, &mut bb.pending_hist.lit01)
                    } else {
                        bb.alt_lit01 = bb.hist.lit01;
                        bb.alt_lit01_pb = bb.hist.lit01_pb;
                        (&mut bb.alt_lit01_pb, &mut bb.alt_lit01)
                    };
                    encode_lit01_adaptive(
                        syms,
                        &byte_counts(syms),
                        TableEffort::Full,
                        hp,
                        &mut bb.lit_enc[slot],
                        &mut bb.rans_scratch,
                        bb.hist.lit01_pb,
                        &bb.hist.lit01,
                        npb,
                        nf,
                    );
                    return;
                }
                LitKind::TopKRaw(max_k) | LitKind::TopKSub(max_k) => {
                    let kk = k63.min(max_k as usize);
                    let kk_u8 = kk as u8;
                    bb.lit_ctx.resize(n_lits, 0);
                    for (dst, &prev) in bb.lit_ctx.iter_mut().zip(&bb.lit_prev) {
                        *dst = map64[prev as usize].min(kk_u8);
                    }
                    bb.lit_enc[slot].push(kk_u8);
                    bb.lit_enc[slot].extend_from_slice(&list64[..kk]);
                    (matches!(cand.kind, LitKind::TopKSub(_)), kk + 1)
                }
                LitKind::KlStickyRaw(nctx) | LitKind::KlStickySub(nctx) => {
                    let kmap = bb.hist.lit_map;
                    bb.lit_ctx.clear();
                    bb.lit_ctx.extend(bb.lit_prev.iter().map(|&prev| kmap[prev as usize]));
                    bb.lit_enc[slot].push(0xC0);
                    (matches!(cand.kind, LitKind::KlStickySub(_)), usize::from(nctx))
                }
                LitKind::KlFreshRaw(nctx, map_idx) | LitKind::KlFreshSub(nctx, map_idx) => {
                    let kmap = bb.hist_scratch.as_ref().expect("scratch").kl_maps[map_idx as usize];
                    bb.lit_ctx.clear();
                    bb.lit_ctx.extend(bb.lit_prev.iter().map(|&prev| kmap[prev as usize]));
                    bb.lit_enc[slot].push(0x80 | (nctx - 1));
                    pack_kl_ctx_map(&kmap, usize::from(nctx), &mut bb.lit_enc[slot]);
                    if slot == 0 {
                        bb.pending_hist.lit_map_valid = true;
                        bb.pending_hist.lit_map_nctx = nctx;
                        bb.pending_hist.lit_map = kmap;
                    } else {
                        bb.alt_lit_map_valid = true;
                        bb.alt_lit_map_nctx = nctx;
                        bb.alt_lit_map = kmap;
                    }
                    (matches!(cand.kind, LitKind::KlFreshSub(_, _)), usize::from(nctx))
                }
                LitKind::KlO2StickyRaw(nctx) => {
                    let o2m = &bb.hist.lit_o2_map;
                    bb.lit_ctx.resize(n_lits, 0);
                    for i in 0..n_lits {
                        let st = (((bb.lit_pos4[i] >> 2) as usize) << 8) | (bb.lit_prev[i] as usize);
                        bb.lit_ctx[i] = o2m[st];
                    }
                    bb.lit_enc[slot].push(0xC1);
                    (false, usize::from(nctx))
                }
                LitKind::KlO2FreshRaw(nctx, map_idx) => {
                    let o2m = bb.hist_scratch.as_ref().expect("scratch").kl_o2_maps[map_idx as usize];
                    bb.lit_ctx.resize(n_lits, 0);
                    for i in 0..n_lits {
                        let st = (((bb.lit_pos4[i] >> 2) as usize) << 8) | (bb.lit_prev[i] as usize);
                        bb.lit_ctx[i] = o2m[st];
                    }
                    bb.lit_enc[slot].push(o2_hdr_for_nctx(usize::from(nctx)));
                    pack_kl_o2_map(&o2m, usize::from(nctx), &mut bb.lit_enc[slot]);
                    if slot == 0 {
                        bb.pending_hist.lit_o2_map_valid = true;
                        bb.pending_hist.lit_o2_map_nctx = nctx;
                        bb.pending_hist.lit_o2_map = o2m;
                    } else {
                        bb.alt_lit_o2_map_valid = true;
                        bb.alt_lit_o2_map_nctx = nctx;
                        **bb.alt_lit_o2_map.get_or_insert_with(|| Box::new([0u8; 1024])) = o2m;
                    }
                    (false, usize::from(nctx))
                }
                LitKind::ClassShift(shift) => {
                    if use_quartered {
                        let nctx = 256usize >> shift;
                        bb.lit_enc[slot].push(shift);
                        let pb = check_ctx_pb(nctx, hp).expect("invalid high_prec nctx");
                        {
                            let hs = bb.hist_scratch.as_mut().expect("scratch");
                            rans4q_class_counts(&bb.lits, u32::from(shift), &mut hs.rows64[..nctx]);
                        }
                        let rows64 = &bb.hist_scratch.as_ref().expect("scratch").rows64;
                        let (npb, nf) = if slot == 0 {
                            (&mut bb.pending_hist.lit_ctx_pb, &mut bb.pending_hist.lit_ctx)
                        } else {
                            let alt = bb.alt_lit_ctx.get_or_insert_with(|| Box::new([[0; 256]; 64]));
                            **alt = bb.hist.lit_ctx;
                            bb.alt_lit_ctx_pb = bb.hist.lit_ctx_pb;
                            (&mut bb.alt_lit_ctx_pb, &mut **alt)
                        };
                        let prev = Some((&bb.hist.lit_ctx_pb, &bb.hist.lit_ctx));
                        let next = Some((npb, nf));
                        match pb {
                            10 => rans4q_class_encode::<10>(
                                &bb.lits, u32::from(shift), &rows64[..nctx], TableEffort::Full,
                                &mut bb.lit_enc[slot], &mut bb.rans_scratch, &mut bb.rans_ctx_scratch,
                                prev, next,
                            ),
                            11 => rans4q_class_encode::<11>(
                                &bb.lits, u32::from(shift), &rows64[..nctx], TableEffort::Full,
                                &mut bb.lit_enc[slot], &mut bb.rans_scratch, &mut bb.rans_ctx_scratch,
                                prev, next,
                            ),
                            12 => rans4q_class_encode::<12>(
                                &bb.lits, u32::from(shift), &rows64[..nctx], TableEffort::Full,
                                &mut bb.lit_enc[slot], &mut bb.rans_scratch, &mut bb.rans_ctx_scratch,
                                prev, next,
                            ),
                            _ => unreachable!(),
                        }
                        return;
                    }
                    bb.lit_ctx.clear();
                    bb.lit_ctx.extend(bb.lit_prev.iter().map(|&prev| prev >> shift));
                    bb.lit_enc[slot].push(shift);
                    (false, 256 >> shift)
                }
                LitKind::PosSub(cfg) => {
                    let (nc, pos_mask, pos_sh, prev_sh) = pos_sub_params(cfg);
                    let pos_mask_u8 = pos_mask as u8;
                    bb.lit_ctx.resize(n_lits, 0);
                    for i in 0..n_lits {
                        bb.lit_ctx[i] = ((bb.lit_pos4[i] & pos_mask_u8) << pos_sh)
                            | (bb.lit_prev[i] >> prev_sh);
                    }
                    (true, nc)
                }
                LitKind::Pos4Raw => {
                    bb.lit_ctx.resize(n_lits, 0);
                    for i in 0..n_lits {
                        bb.lit_ctx[i] = ((bb.lit_pos4[i] & 3) << 3) | (bb.lit_prev[i] >> 5);
                    }
                    (false, 32)
                }
            };
            let syms = if is_sub { bb.lits_sub.as_slice() } else { bb.lits.as_slice() };
            let (npb, nf) = if slot == 0 {
                (&mut bb.pending_hist.lit_ctx_pb, &mut bb.pending_hist.lit_ctx)
            } else {
                let alt = bb.alt_lit_ctx.get_or_insert_with(|| Box::new([[0; 256]; 64]));
                **alt = bb.hist.lit_ctx;
                bb.alt_lit_ctx_pb = bb.hist.lit_ctx_pb;
                (&mut bb.alt_lit_ctx_pb, &mut **alt)
            };
            encode_ctx_adaptive(
                syms,
                &bb.lit_ctx,
                nctx,
                hp,
                &mut bb.lit_enc[slot],
                &mut bb.rans_scratch,
                &mut bb.rans_ctx_scratch,
                &bb.hist.lit_ctx_pb,
                &bb.hist.lit_ctx,
                npb,
                nf,
            );
        };

        let mode_for = |kind: LitKind| -> usize {
            if use_quartered && matches!(kind, LitKind::ClassShift(_)) {
                7
            } else {
                usize::from(kind.wire_mode())
            }
        };
        let c0 = cands[top0];
        let c1 = cands[top1];
        encode_cand(c0, bb, 0);
        best_lit_mode = mode_for(c0.kind);
        best_lit_slot = 0;
        best_lit_sub_cfg = c0.kind.sub_cfg();
        best_lit_high_prec = c0.high_prec;
        if c1.est - c0.est <= 32.0 {
            encode_cand(c1, bb, 1);
            if bb.lit_enc[1].len() < bb.lit_enc[0].len() {
                *bb.pending_hist = (*bb.hist).clone();
                if c1.kind.wire_mode() <= 1 {
                    bb.pending_hist.lit01_pb = bb.alt_lit01_pb;
                    bb.pending_hist.lit01 = bb.alt_lit01;
                } else {
                    bb.pending_hist.lit_ctx_pb = bb.alt_lit_ctx_pb;
                    bb.pending_hist.lit_ctx = **bb.alt_lit_ctx.as_ref().expect("alt_lit_ctx");
                    bb.pending_hist.lit_map_valid = bb.alt_lit_map_valid;
                    bb.pending_hist.lit_map_nctx = bb.alt_lit_map_nctx;
                    bb.pending_hist.lit_map = bb.alt_lit_map;
                    bb.pending_hist.lit_o2_map_valid = bb.alt_lit_o2_map_valid;
                    bb.pending_hist.lit_o2_map_nctx = bb.alt_lit_o2_map_nctx;
                    if let Some(alt_o2) = bb.alt_lit_o2_map.as_ref() {
                        bb.pending_hist.lit_o2_map = **alt_o2;
                    }
                }
                best_lit_mode = mode_for(c1.kind);
                best_lit_slot = 1;
                best_lit_sub_cfg = c1.kind.sub_cfg();
                best_lit_high_prec = c1.high_prec;
            }
        }
    }

    (best_lit_mode, best_lit_slot, best_lit_sub_cfg, best_lit_high_prec)
}

#[derive(Clone, PartialEq)]
enum TokPlan {
    Order0,
    Pos4([usize; 4]),
    Prev {
        hdr: u8,
        nctx: usize,
        map: [u8; 256],
        lens: [usize; 8],
        update_hist_map: bool,
    },
}

fn relabel_tok_kl_clusters(
    map: &mut [u8; 256],
    rows: &[[u32; 256]; 64],
    tots: &[u32; 64],
    k: usize,
    hist: &TableHistory,
) {
    if !hist.tok_prev_valid[..k].iter().any(|&v| v) {
        return;
    }
    let mut cost = [[0.0f64; 64]; 64];
    for i in 0..k {
        for j in 0..k {
            let prev = hist.tok_prev_valid[j].then_some(&hist.tok_prev[j][..]);
            let c = score_ctx_bytes::<12, false>(&rows[i][..244], tots[i], prev);
            cost[i][j] = if i == j { c } else { c + KL_RELABEL_MOVE_PENALTY };
        }
    }
    let mut assign = [0u8; 64];
    hungarian_min_assign(&cost, k, &mut assign);
    let mut id_sum = 0.0;
    let mut opt_sum = 0.0;
    for i in 0..k {
        id_sum += cost[i][i];
        opt_sum += cost[i][assign[i] as usize];
    }
    if opt_sum + KL_RELABEL_MIN_GAIN < id_sum {
        for m in map.iter_mut() {
            *m = assign[*m as usize];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn select_tok_plan(
    cnt_tok1: &[u32; 244],
    tot_tok: u32,
    cnt_tok4: &[[u32; 244]; 4],
    tot_tok4: &[u32; 4],
    allow_tok_prev: bool,
    prev_tot: &[u32; 256],
    hist: &TableHistory,
    hs: &mut LitModeHistScratch,
) -> TokPlan {
    if tot_tok < 512 {
        return TokPlan::Order0;
    }
    let est1 = score_ctx_bytes::<12, false>(
        cnt_tok1,
        tot_tok,
        hist.tok_valid.then_some(&hist.tok[..]),
    ) + 20.0;
    let mut est4 = 12.0;
    for p4 in 0..4 {
        est4 += score_ctx_bytes::<12, false>(
            &cnt_tok4[p4],
            tot_tok4[p4],
            hist.tok_p4_valid[p4].then_some(&hist.tok_p4[p4][..]),
        ) + 20.0;
    }

    let mut best_tp_est = f64::INFINITY;
    let mut best_tp: Option<(u8, usize, [u8; 256], [usize; 8], bool)> = None;

    if allow_tok_prev {
        let score_prev_map = |map: &[u8; 256], nctx: usize, map_bytes: usize, rows: &mut [[u32; 256]; 64]| -> (f64, [usize; 8]) {
            let mut row_tots = [0u32; 64];
            aggregate_map_rows(&hs.cnt256, prev_tot, map, nctx, rows, &mut row_tots);
            let mut est = 1.0 + map_bytes as f64 + (nctx - 1) as f64 * 3.0;
            let mut lens = [0usize; 8];
            for c in 0..nctx {
                lens[c] = row_tots[c] as usize;
                est += score_ctx_bytes::<12, false>(
                    &rows[c][..244],
                    row_tots[c],
                    hist.tok_prev_valid[c].then_some(&hist.tok_prev[c][..]),
                ) + 20.0;
            }
            (est, lens)
        };

        // 1. Sticky reuse of previous KL map (0 map bytes).
        if hist.tok_prev_map_valid && matches!(hist.tok_prev_map_nctx, 4 | 8) {
            let hn = usize::from(hist.tok_prev_map_nctx);
            let (est, lens) = score_prev_map(&hist.tok_prev_map, hn, 0, &mut hs.rows64);
            if est < best_tp_est {
                best_tp_est = est;
                best_tp = Some((0xC0, hn, hist.tok_prev_map, lens, false));
            }
        }

        // 2. Fixed shift-4 (prev >> 6) and shift-8 (prev >> 5) maps (0 map bytes).
        for (hdr, nctx, sh) in [(0x00u8, 4usize, 6u8), (0x01u8, 8usize, 5u8)] {
            let map: [u8; 256] = core::array::from_fn(|b| (b >> sh) as u8);
            let (est, lens) = score_prev_map(&map, nctx, 0, &mut hs.rows64);
            if est < best_tp_est {
                best_tp_est = est;
                best_tp = Some((hdr, nctx, map, lens, false));
            }
        }

        // 3. Fresh KL-means 4-ctx (64 B map) and 8-ctx (96 B map), with Hungarian relabeling.
        if tot_tok >= 1024 {
            let mut nz_off = [0u32; 257];
            let mut order = [0usize; 256];
            let n_active =
                prepare_kl_rows(&hs.cnt256, prev_tot, &mut hs.kl_nz_sym, &mut nz_off, &mut order);
            let active = &order[..n_active];
            for (hdr, nctx, map_bytes, min_toks) in
                [(0x83u8, 4usize, 64usize, 1024u32), (0x87u8, 8usize, 96usize, 2048u32)]
            {
                if tot_tok < min_toks || n_active < nctx {
                    continue;
                }
                let init = if hist.tok_prev_map_valid && usize::from(hist.tok_prev_map_nctx) == nctx {
                    Some(&hist.tok_prev_map)
                } else {
                    None
                };
                let mut map = [0u8; 256];
                kl_means_prepared(
                    &hs.cnt256,
                    prev_tot,
                    active,
                    &hs.kl_nz_sym,
                    &nz_off,
                    nctx,
                    6,
                    init,
                    None,
                    &mut hs.rows64,
                    &mut hs.kl_work,
                    &mut map,
                );
                let mut row_tots = [0u32; 64];
                aggregate_map_rows(&hs.cnt256, prev_tot, &map, nctx, &mut hs.rows64, &mut row_tots);
                relabel_tok_kl_clusters(&mut map, &hs.rows64, &row_tots, nctx, hist);
                let (est, lens) = score_prev_map(&map, nctx, map_bytes, &mut hs.rows64);
                if est < best_tp_est {
                    best_tp_est = est;
                    best_tp = Some((hdr, nctx, map, lens, true));
                }
            }
        }
    }

    let pos4_ok = est4 + 16.0 < est1;
    let prev_ok = best_tp_est + 16.0 < est1;
    if pos4_ok && (!prev_ok || best_tp_est >= est4 - 16.0) {
        TokPlan::Pos4([
            tot_tok4[0] as usize,
            tot_tok4[1] as usize,
            tot_tok4[2] as usize,
            tot_tok4[3] as usize,
        ])
    } else if prev_ok {
        let (hdr, nctx, map, lens, update_hist_map) = best_tp.expect("best_tp");
        TokPlan::Prev { hdr, nctx, map, lens, update_hist_map }
    } else {
        TokPlan::Order0
    }
}

fn should_use_align4(cnt_a4: &[u32; 16], tot_a4: u32, hist: &TableHistory) -> bool {
    if tot_a4 < 64 {
        return false;
    }
    let est_a4 = score_ctx_bytes::<10, false>(
        cnt_a4,
        tot_a4,
        hist.align4_valid.then_some(&hist.align4[..]),
    ) + 20.0;
    est_a4 + 4.0 < 0.5 * f64::from(tot_a4)
}

/// Starts a coded block in `bb.encoded`: its modes and the size of every stream.
fn put_block_header(
    bb: &mut BlockBuffers,
    flags: u8,
    use_align4: bool,
    n_seqs: usize,
    last_ll: u32,
) {
    bb.encoded.clear();
    bb.encoded.push(flags);
    put_varint_u32(&mut bb.encoded, bb.lits.len() as u32);
    put_varint_u32(&mut bb.encoded, n_seqs as u32);
    if n_seqs > 0 {
        for slots in &bb.off_slots {
            put_varint_u32(&mut bb.encoded, slots.len() as u32);
        }
        if use_align4 {
            put_varint_u32(&mut bb.encoded, bb.align4.len() as u32);
        }
        put_varint_u32(&mut bb.encoded, last_ll);
        put_varint_u32(&mut bb.encoded, bb.extra_ll.len() as u32);
        put_varint_u32(&mut bb.encoded, bb.extra_ml.len() as u32);
        put_varint_u32(&mut bb.encoded, bb.extra_bits.buf.len() as u32);
    }
}

/// Appends the streams after the tokens to `bb.encoded`: offset slots, align4, length slots and
/// raw bits.
fn put_slot_streams(bb: &mut BlockBuffers, effort: TableEffort, use_align4: bool) {
    let BlockBuffers { encoded, rans_scratch, hist, pending_hist, .. } = bb;
    let mut put = |syms: &[u8], nsym: usize, prev: (bool, &[u16]), next: (&mut bool, &mut [u16])| {
        rans4_encode_counted::<10>(
            syms,
            &byte_counts(syms)[..nsym],
            effort,
            encoded,
            rans_scratch,
            prev.0.then_some(prev.1),
            Some(next),
        );
    };
    for (ls, slots) in bb.off_slots.iter().enumerate() {
        put(
            slots,
            64,
            (hist.off_valid[ls], &hist.off[ls]),
            (&mut pending_hist.off_valid[ls], &mut pending_hist.off[ls]),
        );
    }
    if use_align4 {
        put(
            &bb.align4,
            16,
            (hist.align4_valid, &hist.align4),
            (&mut pending_hist.align4_valid, &mut pending_hist.align4),
        );
    }
    put(
        &bb.extra_ll,
        48,
        (hist.ell_valid, &hist.ell),
        (&mut pending_hist.ell_valid, &mut pending_hist.ell),
    );
    put(
        &bb.extra_ml,
        48,
        (hist.eml_valid, &hist.eml),
        (&mut pending_hist.eml_valid, &mut pending_hist.eml),
    );
    bb.encoded.extend_from_slice(&bb.extra_bits.buf);
}

/// Writes the streams of a block to `bb.encoded`: the counts, the literal stream of
/// `lit_slot`, then the sequence streams as `bb` holds them.
#[allow(clippy::too_many_arguments)]
fn assemble_block(
    bb: &mut BlockBuffers,
    lit_mode: usize,
    lit_slot: usize,
    lit_sub_cfg: u8,
    lit_high_prec: bool,
    use_align4: bool,
    n_seqs: usize,
    tok_plan: TokPlan,
    last_ll: u32,
) {
    let has_seqs = n_seqs > 0;
    let blk_align4 = has_seqs && use_align4;
    let blk_tok = if has_seqs { tok_plan } else { TokPlan::Order0 };
    let has_tok_p4 = matches!(blk_tok, TokPlan::Pos4(_));
    let has_tok_prev = matches!(blk_tok, TokPlan::Prev { .. });
    debug_assert!(!(lit_mode == 4 && has_tok_prev));
    let flags = (lit_mode as u8)
        | if blk_align4 { 8u8 } else { 0u8 }
        | if has_tok_p4 { 16u8 } else { 0u8 }
        | if lit_mode == 4 {
            (lit_sub_cfg & 3) << 5
        } else if has_tok_prev {
            32u8
        } else {
            0u8
        }
        | if lit_high_prec { 0x80u8 } else { 0u8 };
    put_block_header(bb, flags, blk_align4, n_seqs, last_ll);
    bb.encoded.extend_from_slice(&bb.lit_enc[lit_slot]);
    if !has_seqs {
        return;
    }
    match blk_tok {
        TokPlan::Pos4(lens) => {
            for &len in &lens[..3] {
                put_varint_u32(&mut bb.encoded, len as u32);
            }
            let mut start = 0usize;
            for p4 in 0..4 {
                let len = lens[p4];
                rans4_encode_with_hist::<12>(
                    &bb.lit_ctx[start..start + len],
                    244,
                    &mut bb.encoded,
                    &mut bb.rans_scratch,
                    bb.hist.tok_p4_valid[p4].then_some(&bb.hist.tok_p4[p4][..]),
                    Some((&mut bb.pending_hist.tok_p4_valid[p4], &mut bb.pending_hist.tok_p4[p4])),
                );
                start += len;
            }
        }
        TokPlan::Prev { hdr, nctx, map, lens, update_hist_map } => {
            bb.encoded.push(hdr);
            if update_hist_map {
                pack_tok_prev_map(&map, nctx, &mut bb.encoded);
                bb.pending_hist.tok_prev_map = map;
                bb.pending_hist.tok_prev_map_nctx = nctx as u8;
                bb.pending_hist.tok_prev_map_valid = true;
            }
            for &len in &lens[..nctx - 1] {
                put_varint_u32(&mut bb.encoded, len as u32);
            }
            let mut start = 0usize;
            for c in 0..nctx {
                let len = lens[c];
                rans4_encode_with_hist::<12>(
                    &bb.lit_ctx[start..start + len],
                    244,
                    &mut bb.encoded,
                    &mut bb.rans_scratch,
                    bb.hist.tok_prev_valid[c].then_some(&bb.hist.tok_prev[c][..]),
                    Some((
                        &mut bb.pending_hist.tok_prev_valid[c],
                        &mut bb.pending_hist.tok_prev[c],
                    )),
                );
                start += len;
            }
        }
        TokPlan::Order0 => {
            rans4_encode_with_hist::<12>(
                &bb.tokens,
                244,
                &mut bb.encoded,
                &mut bb.rans_scratch,
                bb.hist.tok_valid.then_some(&bb.hist.tok[..]),
                Some((&mut bb.pending_hist.tok_valid, &mut bb.pending_hist.tok)),
            );
        }
    }
    put_slot_streams(bb, TableEffort::Full, blk_align4);
}

/// Test-only stage timings of the optimal encoder (see the ignored `prof_encode_file` test).
#[cfg(test)]
mod enc_prof {
    use std::cell::{Cell, RefCell};
    use std::time::Instant;

    pub(super) const SPLIT: usize = 0;
    pub(super) const MF: usize = 1;
    /// DP pass `p` is `DP0 + 2 * p`, the price update after it `DP0 + 2 * p + 1`.
    pub(super) const DP0: usize = 2;
    pub(super) const EMIT: usize = 10;
    pub(super) const REPLAY: usize = 11;
    pub(super) const OTHER: usize = 12;
    pub(super) const STAGES: usize = 13;
    pub(super) const NAMES: [&str; STAGES] =
        [
            "split", "mf", "dp0", "upd0", "dp1", "upd1", "dp2", "upd2",
            "dp3", "upd3", "emit", "replay", "other",
        ];

    #[derive(Clone, Copy, Default, Debug)]
    pub(super) struct Sums {
        pub ns: [u64; STAGES],
        pub blocks: u64,
        pub positions: u64,
        pub searched: u64,
        pub match_words: u64,
        pub seqs: u64,
        /// DP event counts, summed over passes: expanded states, repeat-distance hits and
        /// the bytes their lengths compared, length relaxations of repeat and normal
        /// matches, normal matches, lookahead hits and their compared bytes, repeat matches
        /// skipped for secondary states, matches offered eight lengths at a time.
        pub dp: DpCounts,
    }

    #[derive(Clone, Copy, Default, Debug)]
    pub(super) struct DpCounts {
        pub states: u64,
        pub rep_hits: u64,
        pub rep_bytes: u64,
        pub rep_relax: u64,
        pub norm_matches: u64,
        pub norm_relax: u64,
        pub la_hits: u64,
        pub la_bytes: u64,
        pub sec_skips: u64,
        pub wide: u64,
    }

    impl DpCounts {
        pub(super) fn add(&mut self, o: &Self) {
            self.states += o.states;
            self.rep_hits += o.rep_hits;
            self.rep_bytes += o.rep_bytes;
            self.rep_relax += o.rep_relax;
            self.norm_matches += o.norm_matches;
            self.norm_relax += o.norm_relax;
            self.la_hits += o.la_hits;
            self.la_bytes += o.la_bytes;
            self.sec_skips += o.sec_skips;
            self.wide += o.wide;
        }
    }

    thread_local! {
        pub(super) static SUMS: RefCell<Option<Sums>> = const { RefCell::new(None) };
        static LAST: Cell<Option<Instant>> = const { Cell::new(None) };
    }

    /// Charges the time since the previous lap to `stage`.
    pub(super) fn lap(stage: usize) {
        SUMS.with(|s| {
            if let Some(s) = s.borrow_mut().as_mut() {
                let now = Instant::now();
                if let Some(prev) = LAST.replace(Some(now)) {
                    s.ns[stage] += (now - prev).as_nanos() as u64;
                }
            }
        });
    }

    pub(super) fn count(f: impl FnOnce(&mut Sums)) {
        SUMS.with(|s| {
            if let Some(s) = s.borrow_mut().as_mut() {
                f(s);
            }
        });
    }

    pub(super) fn start() {
        SUMS.with(|s| *s.borrow_mut() = Some(Sums::default()));
        LAST.set(Some(Instant::now()));
    }

    pub(super) fn take() -> Sums {
        LAST.set(None);
        SUMS.with(|s| s.borrow_mut().take().unwrap_or_default())
    }
}

#[cfg(not(test))]
mod enc_prof {
    pub(super) const SPLIT: usize = 0;
    pub(super) const MF: usize = 1;
    pub(super) const DP0: usize = 2;
    pub(super) const EMIT: usize = 10;
    pub(super) const REPLAY: usize = 11;
    #[inline(always)]
    pub(super) fn lap(_stage: usize) {}
}

/// Levels 1 to 3 start no match in the last bytes of a block. All their loads, and the 16 bytes a
/// sequence copies, lie in the block that way without a check for each.
const FAST_TAIL: usize = 24;

/// Farthest match of levels 1 to 3, one with 25 raw bits. Instead of testing every distance, they
/// start their tables again at each multiple of it.
const FAST_REACH: usize = 1 << 27;
const _: () = assert!(FAST_REACH.is_multiple_of(fast_block::MAX_BLOCK));

/// Width of the table of level 1, 128 KiB.
// One bit less: 188 files take 0.8 % more, and 2 to 3 % less time to compress.
const L1_BITS: u32 = 15;
/// Widths of the two tables of levels 2 and 3, 640 KiB and 1 MiB in all.
const LONG_BITS: u32 = 17;
const SHORT_BITS: u32 = 15;

struct FastWorkerState {
    /// Last position of each hash: of 7 bytes at level 1, of 8 bytes at levels 2 and 3.
    long: Vec<u32>,
    /// Level 2: last position of each hash of 6 bytes.
    short: Vec<u32>,
    /// Level 3: last four positions of each hash of 4 bytes, the newest in the low bits.
    short4: Vec<u128>,
    /// [`FAST_REACH`], less in tests.
    reach: usize,
    coder: fast_block::Encoder,
}

impl FastWorkerState {
    fn new() -> Self {
        Self {
            long: Vec::new(),
            short: Vec::new(),
            short4: Vec::new(),
            reach: FAST_REACH,
            coder: fast_block::Encoder::new(),
        }
    }
}

// Keep the full table for large chunks and scale smaller tables by input length.
fn small_hash_bits(len: usize, full_bits: u32) -> u32 {
    if len >= 256 * 1024 {
        full_bits
    } else {
        len.div_ceil(2)
            .max(16)
            .next_power_of_two()
            .ilog2()
            .min(full_bits)
    }
}

fn reset_hash<T: Copy>(table: &mut Vec<T>, bits: u32, empty: T) -> &mut [T] {
    table.clear();
    table.resize(1 << bits, empty);
    table
}

/// `table` with `1 << bits` entries, whatever they hold: the parse fills them.
fn sized_hash<T: Copy + Default>(table: &mut Vec<T>, bits: u32) -> &mut [T] {
    if table.capacity() < 1 << bits {
        *table = vec![T::default(); 1 << bits];
    } else if table.len() != 1 << bits {
        table.clear();
        table.resize(1 << bits, T::default());
    }
    table
}

/// `bits`-wide hash of the first `LEN` bytes at `p` (result `< 1 << bits`).
/// Multiplier `0xCF1B_BCDC_B7A5_6463` is Yann Collet's Zstandard `prime8bytes` (BSD-3-Clause).
///
/// # Safety
/// `p` must be valid for reads of 8 bytes.
#[inline(always)]
unsafe fn hash_bytes<const LEN: u32>(p: *const u8, bits: u32) -> usize {
    // SAFETY: caller guarantees `p` is valid for 8 bytes.
    let v = unsafe { load_u64_le(p) } << (64 - 8 * LEN);
    (v.wrapping_mul(0xCF1B_BCDC_B7A5_6463) >> (64 - bits)) as usize
}

/// Equal bytes at `a` and `b`, 16 at most.
///
/// # Safety
/// Both must be valid for reads of 16 bytes.
#[inline(always)]
unsafe fn same16(a: *const u8, b: *const u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: x86-64 has SSE2, and the caller guarantees the bytes.
    unsafe {
        use core::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
        let equal = _mm_cmpeq_epi8(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
        // The mask has 16 bits: when all are set, the one above them ends the count.
        (!_mm_movemask_epi8(equal)).trailing_zeros() as usize
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: the caller guarantees the bytes.
    unsafe {
        let word = |p: *const u8| u128::from_le_bytes(p.cast::<[u8; 16]>().read_unaligned());
        (word(a) ^ word(b)).trailing_zeros() as usize / 8
    }
}

/// [`match_len_fast`] where `b` has 16 bytes or more before `end`.
///
/// # Safety
/// `b..end` must be readable, 16 bytes or more, and `a` for as many bytes.
#[inline(always)]
unsafe fn match_len16(a: *const u8, b: *const u8, end: *const u8) -> usize {
    // SAFETY: the same contract; the bytes after the first 16 are read when those are equal.
    unsafe {
        let same = same16(a, b);
        if same < 16 { same } else { 16 + match_len_fast(a.add(16), b.add(16), end) }
    }
}

/// Equal bytes in front of `a` and `b`, `max` at most.
///
/// # Safety
/// `a` must have `room` readable bytes in front of it, and `b` as many.
#[inline(always)]
unsafe fn match_len_back(a: *const u8, b: *const u8, max: usize, room: usize) -> usize {
    // SAFETY: no load goes further back than `room` bytes.
    unsafe {
        if room >= 8 {
            let diff = load_u64_le(a.sub(8)) ^ load_u64_le(b.sub(8));
            let same = (diff.leading_zeros() / 8) as usize;
            if same < 8 || max <= 8 {
                return same.min(max);
            }
        }
        let max = max.min(room);
        (0..max).take_while(|i| *a.sub(i + 1) == *b.sub(i + 1)).count()
    }
}

/// Codes a chunk at levels 1 to 3, block by block. `parse` puts the sequences of a block in the
/// sink. It gets the place of the block, the repeated offsets, which it updates, and the price of
/// a literal in 16ths of a bit, and returns the end of the last match, or the start of the block.
#[inline(always)]
fn compress_fast_blocks(
    src: &[u8],
    out: &mut Vec<u8>,
    coder: &mut fast_block::Encoder,
    mut parse: impl for<'a> FnMut(
        core::ops::Range<usize>,
        &mut [u32; 4],
        i32,
        fast_block::Sink<'a>,
    ) -> (fast_block::Sink<'a>, usize),
) {
    coder.forget();
    let mut rep = [1u32, 4, 8, 16];
    // 6 bits, until a block tells.
    let mut lit_price = 96;
    let mut start = 0;
    while start < src.len() {
        let end = src.len().min(start + fast_block::MAX_BLOCK);
        let saved_rep = rep;
        let mut sink = coder.start(end - start);
        let mut anchor = start;
        if end - start > FAST_TAIL {
            (sink, anchor) = parse(start..end, &mut rep, lit_price, sink);
        }
        sink.finish(&src[anchor..end]);
        let block = coder.emit(&src[start..end], end - anchor, out);
        if !block.with_matches {
            rep = saved_rep;
        }
        lit_price = block.lit_price.unwrap_or(lit_price);
        start = end;
    }
}

/// Level 1: matches of 4 bytes or more, from one table.
fn compress_chunk_l1(src: &[u8], out: &mut Vec<u8>, st: &mut FastWorkerState) {
    let bits = small_hash_bits(src.len(), L1_BITS);
    let table = sized_hash(&mut st.long, bits);
    if bits == L1_BITS {
        parse_l1::<true>(src, out, table, st.reach, &mut st.coder);
    } else {
        parse_l1::<false>(src, out, table, st.reach, &mut st.coder);
    }
}

/// `FULL`: the table has `L1_BITS`, a constant that takes no register in the loop.
fn parse_l1<const FULL: bool>(
    src: &[u8],
    out: &mut Vec<u8>,
    table: &mut [u32],
    reach: usize,
    coder: &mut fast_block::Encoder,
) {
    let bits = if FULL { L1_BITS } else { table.len().ilog2() };
    assert!(table.len() == 1 << bits);
    let src_ptr = src.as_ptr();
    compress_fast_blocks(src, out, coder, |block, reps, _, mut sink| {
        let mut ip0 = block.start;
        if ip0.is_multiple_of(reach) {
            // An entry no position has taken holds this one, a candidate like any other for
            // the positions after it.
            table.fill(ip0 as u32);
            ip0 += 1;
        }
        let table = table.as_mut_ptr();
        let ilimit = block.end - FAST_TAIL;
        let mut anchor = block.start;
        let mut rep = *reps;
        // A match is not searched, but its third position goes in the table: nearer than what it
        // repeats, it keeps those bytes there for the next time.
        // SAFETY: matches start at `ilimit` or before, so 24 bytes can be read there, and they
        // are measured up to the end of the block. The table is as large as its hash. It only
        // holds positions before the one searched: those a match covers, never one after it.
        // Repeated offsets are distances of matches before this position, or the first two of
        // the chunk: 1 is tested from position 1 on, and 4 behind a match that starts there.
        unsafe {
            let at = |p: usize| src_ptr.add(p);
            let hash = |p: usize| hash_bytes::<7>(at(p), bits);
            let bend = at(block.end);
            'block: loop {
                // Positions go in pairs, `ip0` and `ip1` next to each other and `ip2` the first
                // of the next pair. Each is hashed and its candidate loaded while the one before
                // it is tested. The last offset is tested at `ip2` alone.
                let mut step = 2;
                let mut next_step = ip0 + 128;
                let mut ip1 = ip0 + 1;
                let mut ip2 = ip0 + step;
                if ip2 >= ilimit {
                    break;
                }
                let r0 = rep[0] as usize;
                let rep_ptr = src_ptr.wrapping_sub(r0);
                let mut h0 = hash(ip0);
                let mut h1 = hash(ip1);
                let mut cand = *table.add(h0) as usize;
                loop {
                    *table.add(h0) = ip0 as u32;
                    if load_u32_le(rep_ptr.wrapping_add(ip2)) == load_u32_le(at(ip2)) {
                        *table.add(h1) = ip1 as u32;
                        let back = match_len_back(at(ip2), at(ip2 - r0), ip2 - anchor, ip2 - r0);
                        let ml = 4 + match_len16(at(ip2 - r0 + 4), at(ip2 + 4), bend);
                        sink.push_rep(at(anchor), ip2 - back - anchor, back + ml - 2, 0);
                        *table.add(hash(ip2 + 2)) = (ip2 + 2) as u32;
                        ip0 = ip2 + ml;
                        break;
                    }
                    let found = 'pair: {
                        if load_u32_le(at(cand)) == load_u32_le(at(ip0)) {
                            *table.add(h1) = ip1 as u32;
                            break 'pair true;
                        }
                        cand = *table.add(h1) as usize;
                        h0 = h1;
                        h1 = hash(ip2);
                        ip0 = ip1;
                        ip1 = ip2;
                        *table.add(h0) = ip0 as u32;
                        if load_u32_le(at(cand)) == load_u32_le(at(ip0)) {
                            // With a longer step, `ip1` may lie behind the match.
                            if step <= 4 {
                                *table.add(h1) = ip1 as u32;
                            }
                            break 'pair true;
                        }
                        false
                    };
                    if found {
                        let back = match_len_back(at(ip0), at(cand), ip0 - anchor, cand);
                        let ml = 4 + match_len16(at(cand + 4), at(ip0 + 4), bend);
                        let off = (ip0 - cand) as u32;
                        sink.push_new(at(anchor), ip0 - back - anchor, back + ml - 2, off);
                        rep = [off, rep[0], rep[1], rep[2]];
                        *table.add(hash(ip0 + 2)) = (ip0 + 2) as u32;
                        ip0 += ml;
                        break;
                    }
                    cand = *table.add(h1) as usize;
                    ip2 += 1;
                    h0 = h1;
                    h1 = hash(ip2);
                    ip0 = ip1;
                    ip1 = ip2;
                    ip2 = ip0 + step;
                    if ip2 >= next_step {
                        step += 1;
                        next_step += 128;
                        bt_opt::prefetch_t0(src_ptr.wrapping_add(ip1 + 64));
                        bt_opt::prefetch_t0(src_ptr.wrapping_add(ip1 + 128));
                    }
                    if ip1 + step > ilimit {
                        break 'block;
                    }
                }
                anchor = ip0;
                if ip0 <= ilimit {
                    *table.add(hash(ip0 - 2)) = (ip0 - 2) as u32;
                    // The offset before the last one often goes on where a match ends.
                    while ip0 <= ilimit && load_u32_le(at(ip0)) == load_u32_le(at(ip0 - rep[1] as usize)) {
                        let ml = 4 + match_len16(at(ip0 - rep[1] as usize + 4), at(ip0 + 4), bend);
                        *table.add(hash(ip0)) = ip0 as u32;
                        sink.push_rep(at(ip0), 0, ml - 2, 1);
                        rep.swap(0, 1);
                        ip0 += ml;
                        anchor = ip0;
                    }
                }
            }
        }
        *reps = rep;
        (sink, anchor)
    });
}

/// Level 2: matches of 4 bytes or more from two tables, and of 3 or more at the last offset.
fn compress_chunk_l2(src: &[u8], out: &mut Vec<u8>, st: &mut FastWorkerState) {
    let (long_bits, short_bits) =
        (small_hash_bits(src.len(), LONG_BITS), small_hash_bits(src.len(), SHORT_BITS));
    let tables = (sized_hash(&mut st.long, long_bits), sized_hash(&mut st.short, short_bits));
    if long_bits == LONG_BITS {
        parse_l2::<true>(src, out, tables, st.reach, &mut st.coder);
    } else {
        parse_l2::<false>(src, out, tables, st.reach, &mut st.coder);
    }
}

/// `FULL`: as for [`parse_l1`].
fn parse_l2<const FULL: bool>(
    src: &[u8],
    out: &mut Vec<u8>,
    (long, short): (&mut [u32], &mut [u32]),
    reach: usize,
    coder: &mut fast_block::Encoder,
) {
    let (long_bits, short_bits) =
        if FULL { (LONG_BITS, SHORT_BITS) } else { (long.len().ilog2(), short.len().ilog2()) };
    assert!(long.len() == 1 << long_bits && short.len() == 1 << short_bits);
    let src_ptr = src.as_ptr();
    compress_fast_blocks(src, out, coder, |block, reps, _, mut sink| {
        let mut ip = block.start;
        if ip.is_multiple_of(reach) {
            long.fill(ip as u32);
            short.fill(ip as u32);
            ip += 1;
        }
        let (long, short) = (long.as_mut_ptr(), short.as_mut_ptr());
        let ilimit = block.end - FAST_TAIL;
        let mut anchor = block.start;
        let mut rep = *reps;
        // SAFETY: as for level 1. A match that starts at `ilimit` is one of 8 bytes, whose
        // measure goes on with the last 16 of the block.
        unsafe {
            let at = |p: usize| src_ptr.add(p);
            let long_at = |p: usize| long.add(hash_bytes::<8>(at(p), long_bits));
            let short_at = |p: usize| short.add(hash_bytes::<6>(at(p), short_bits));
            let bend = at(block.end);
            'block: loop {
                let mut step = 1;
                let mut next_step = ip + 256;
                let mut ip1 = ip + 1;
                if ip1 > ilimit {
                    break;
                }
                let r0 = rep[0] as usize;
                let mut long_slot = long_at(ip);
                let mut far = *long_slot as usize;
                let searched = loop {
                    let short_slot = short_at(ip);
                    let near = *short_slot as usize;
                    *long_slot = ip as u32;
                    *short_slot = ip as u32;
                    // Three bytes at the next position, by the last offset.
                    let start = ip + 1;
                    if (load_u32_le(at(start)) ^ load_u32_le(at(start - r0))) << 8 == 0 {
                        let back = match_len_back(at(start), at(start - r0), start - anchor, start - r0);
                        let ml = 3 + match_len16(at(start - r0 + 3), at(start + 3), bend);
                        sink.push_rep(at(anchor), start - back - anchor, back + ml - 2, 0);
                        anchor = start + ml;
                        break ip;
                    }
                    let next_slot = long_at(ip1);
                    let word = load_u64_le(at(ip));
                    let found = 'found: {
                        if load_u64_le(at(far)) == word {
                            break 'found Some((ip, far, 8 + match_len16(at(far + 8), at(ip + 8), bend)));
                        }
                        far = *next_slot as usize;
                        if load_u32_le(at(near)) == word as u32 {
                            let ml = 4 + match_len16(at(near + 4), at(ip + 4), bend);
                            // The next position may have a longer one.
                            if load_u64_le(at(far)) == load_u64_le(at(ip1)) {
                                let next_ml = 8 + match_len16(at(far + 8), at(ip1 + 8), bend);
                                if next_ml > ml {
                                    break 'found Some((ip1, far, next_ml));
                                }
                            }
                            break 'found Some((ip, near, ml));
                        }
                        None
                    };
                    if let Some((start, from, ml)) = found {
                        // With a longer step, `ip1` may lie behind the match.
                        if step < 4 {
                            *next_slot = ip1 as u32;
                        }
                        let back = match_len_back(at(start), at(from), start - anchor, from);
                        let off = (start - from) as u32;
                        sink.push_new(at(anchor), start - back - anchor, back + ml - 2, off);
                        rep = [off, rep[0], rep[1], rep[2]];
                        anchor = start + ml;
                        break ip;
                    }
                    if ip1 >= next_step {
                        step += 1;
                        next_step += 256;
                        bt_opt::prefetch_t0(src_ptr.wrapping_add(ip1 + 64));
                        bt_opt::prefetch_t0(src_ptr.wrapping_add(ip1 + 128));
                    }
                    ip = ip1;
                    ip1 += step;
                    long_slot = next_slot;
                    if ip1 > ilimit {
                        break 'block;
                    }
                };
                ip = anchor;
                if ip <= ilimit {
                    *long_at(searched + 2) = (searched + 2) as u32;
                    *long_at(ip - 2) = (ip - 2) as u32;
                    *short_at(searched + 2) = (searched + 2) as u32;
                    *short_at(ip - 1) = (ip - 1) as u32;
                    while ip <= ilimit && load_u32_le(at(ip)) == load_u32_le(at(ip - rep[1] as usize)) {
                        let ml = 4 + match_len16(at(ip - rep[1] as usize + 4), at(ip + 4), bend);
                        *short_at(ip) = ip as u32;
                        *long_at(ip) = ip as u32;
                        sink.push_rep(at(ip), 0, ml - 2, 1);
                        rep.swap(0, 1);
                        ip += ml;
                        anchor = ip;
                    }
                }
            }
        }
        *reps = rep;
        (sink, anchor)
    });
}

/// Level 3: matches of 4 bytes or more from a table of positions and one of buckets of four, of 3
/// or more at repeated offsets, and a look at the next two positions for a better one.
fn compress_chunk_l3(src: &[u8], out: &mut Vec<u8>, st: &mut FastWorkerState) {
    let (long_bits, short_bits) =
        (small_hash_bits(src.len(), LONG_BITS), small_hash_bits(src.len(), SHORT_BITS));
    let tables = (sized_hash(&mut st.long, long_bits), sized_hash(&mut st.short4, short_bits));
    if long_bits == LONG_BITS {
        parse_l3::<true>(src, out, tables, st.reach, &mut st.coder);
    } else {
        parse_l3::<false>(src, out, tables, st.reach, &mut st.coder);
    }
}

/// `FULL`: as for [`parse_l1`].
///
/// Which candidates of a position match is close to random, and a misprediction takes longer than
/// all their tests: these are made together, and the longest match is kept without a branch.
fn parse_l3<const FULL: bool>(
    src: &[u8],
    out: &mut Vec<u8>,
    (long, short): (&mut [u32], &mut [u128]),
    reach: usize,
    coder: &mut fast_block::Encoder,
) {
    /// A match this long is taken without a look at the next positions.
    const NICE_LEN: usize = 64;
    /// Positions after a match where a better one is looked for.
    const LAZY: usize = 2;
    /// What a match must save, and one at a later position more than the one before it, in 16ths
    /// of a bit.
    const MIN_GAIN: i32 = 32;
    /// Bytes of a match that enter the short table, after the first eight.
    const FILL: usize = 64;

    #[derive(Clone, Copy)]
    struct Found {
        start: usize,
        from: usize,
        len: usize,
        off_type: u32,
        gain: i32,
    }

    let (long_bits, short_bits) =
        if FULL { (LONG_BITS, SHORT_BITS) } else { (long.len().ilog2(), short.len().ilog2()) };
    assert!(long.len() == 1 << long_bits && short.len() == 1 << short_bits);
    let src_ptr = src.as_ptr();
    compress_fast_blocks(src, out, coder, |block, reps, lit_price, mut sink| {
        let mut ip = block.start;
        if ip.is_multiple_of(reach) {
            long.fill(ip as u32);
            short.fill(ip as u128 * (1 | 1 << 32 | 1 << 64 | 1 << 96));
            ip += 1;
        }
        let (long, short) = (long.as_mut_ptr(), short.as_mut_ptr());
        let ilimit = block.end - FAST_TAIL;
        let mut anchor = block.start;
        let mut rep = *reps;

        // What a match saves: its bytes as literals, less a token and an offset.
        let gain_new = |len: usize, off: usize| {
            lit_price * len as i32 - 16 * (off as u32 | 1).ilog2() as i32 - 136
        };
        let gain_rep = |len: usize, off_type: usize| {
            lit_price * len as i32 - if off_type == 0 { 96 } else { 104 }
        };

        // SAFETY: as for level 1, with searches up to `ilimit` and a match by the last offset one
        // position later at most, of 3 bytes and more. The last position looked at lies inside
        // the match taken or before it: two bytes after its start at most.
        unsafe {
            let at = |p: usize| src_ptr.add(p);
            let long_at = |p: usize| long.add(hash_bytes::<8>(at(p), long_bits));
            let short_at = |p: usize| short.add(hash_bytes::<4>(at(p), short_bits));
            let bend = at(block.end);
            // Enters `p` in both tables. Returns the candidates it finds there, those of its
            // bucket first, from the newest to the oldest.
            let enter = |p: usize| -> [usize; 5] {
                let slot = long_at(p);
                let far = *slot as usize;
                *slot = p as u32;
                let bucket = short_at(p);
                let old = *bucket;
                *bucket = old << 32 | p as u128;
                let (new, old) = (old as u64, (old >> 64) as u64);
                [new as u32 as usize, (new >> 32) as usize, old as u32 as usize, (old >> 32) as usize, far]
            };
            let mut step = 1;
            let mut next_step = ip + 1024;
            'block: loop {
                let r0 = rep[0] as usize;
                let mut best = loop {
                    if ip > ilimit {
                        break 'block;
                    }
                    let cands = enter(ip);
                    let start = ip + 1;
                    if (load_u32_le(at(start)) ^ load_u32_le(at(start - r0))) << 8 == 0 {
                        let from = start - r0;
                        let len = 3 + match_len16(at(from + 3), at(start + 3), bend);
                        break Found { start, from, len, off_type: 0, gain: gain_rep(len, 0) };
                    }
                    let word = load_u32_le(at(ip));
                    if cands.into_iter().fold(false, |hit, c| hit | (load_u32_le(at(c)) == word)) {
                        let (mut from, mut len, mut whole) = (0, 0, 0u32);
                        for (i, c) in cands.into_iter().enumerate() {
                            let same = same16(at(c), at(ip));
                            let longer = same > len;
                            len = core::hint::select_unpredictable(longer, same, len);
                            from = core::hint::select_unpredictable(longer, c, from);
                            whole |= u32::from(same == 16) << i;
                        }
                        while whole != 0 {
                            let c = cands[whole.trailing_zeros() as usize];
                            whole &= whole - 1;
                            let same = 16 + match_len_fast(at(c + 16), at(ip + 16), bend);
                            if same > len {
                                len = same;
                                from = c;
                            }
                        }
                        break Found { start: ip, from, len, off_type: NEW_OFFSET, gain: gain_new(len, ip - from) };
                    }
                    if ip >= next_step {
                        step += 1;
                        next_step += 1024;
                        bt_opt::prefetch_t0(src_ptr.wrapping_add(ip + 64));
                        bt_opt::prefetch_t0(src_ptr.wrapping_add(ip + 128));
                    }
                    ip += step;
                };

                let mut left = LAZY;
                while left != 0 && best.len < NICE_LEN && ip < ilimit {
                    ip += 1;
                    left -= 1;
                    let [near @ .., far] = enter(ip);
                    let word = load_u32_le(at(ip));
                    let need = best.gain + MIN_GAIN;
                    for (off_type, &r) in rep.iter().enumerate() {
                        let r = r as usize;
                        if r <= ip && (load_u32_le(at(ip - r)) ^ word) << 8 == 0 {
                            let len = 3 + match_len16(at(ip - r + 3), at(ip + 3), bend);
                            let gain = gain_rep(len, off_type);
                            if gain > need && gain > best.gain {
                                best = Found { start: ip, from: ip - r, len, off_type: off_type as u32, gain };
                                left = LAZY;
                            }
                        }
                    }
                    if ip + best.len >= block.end {
                        break;
                    }
                    // Only a longer match can be better: its last bytes are compared first. They
                    // go one byte past the best one, so none of these takes the last of the block.
                    let mut look_at = |c: usize| {
                        debug_assert!(ip + best.len < block.end);
                        let tail = best.len - 3;
                        if load_u32_le(at(c + tail)) == load_u32_le(at(ip + tail)) {
                            let len = match_len16(at(c), at(ip), bend.sub(1));
                            let gain = gain_new(len, ip - c);
                            if gain > need && gain > best.gain && len >= 4 {
                                best = Found { start: ip, from: c, len, off_type: NEW_OFFSET, gain };
                                left = LAZY;
                            }
                        }
                    };
                    // Not one loop over the five: it takes 5 % longer to compress.
                    look_at(far);
                    for c in near {
                        look_at(c);
                    }
                }
                if best.gain < MIN_GAIN {
                    ip += 1;
                    continue;
                }

                let Found { start, from, len, off_type, .. } = best;
                let back = match_len_back(at(start), at(from), start - anchor, from);
                let off = (start - from) as u32;
                if off_type == NEW_OFFSET {
                    sink.push_new(at(anchor), start - back - anchor, back + len - 2, off);
                    rep = [off, rep[0], rep[1], rep[2]];
                } else {
                    sink.push_rep(at(anchor), start - back - anchor, back + len - 2, off_type);
                    apply_rep_update(&mut rep, off_type as u8, off);
                }
                let mut fill = ip + 1;
                ip = start + len;
                anchor = ip;
                step = 1;
                next_step = ip + 1024;
                if ip <= ilimit {
                    // The rest of the match, eight positions at a time. Each takes the place of
                    // the newest one in its bucket: the older ones stay.
                    let last = ip - 1;
                    let fill_end = ip.min(fill + 8 + FILL);
                    while fill < fill_end {
                        for i in 0..8 {
                            let p = (fill + i).min(last);
                            *short_at(p).cast::<u32>() = p as u32;
                        }
                        fill += 8;
                    }
                    *long_at(ip - 2) = (ip - 2) as u32;
                    while ip <= ilimit && load_u32_le(at(ip)) == load_u32_le(at(ip - rep[1] as usize)) {
                        let ml = 4 + match_len16(at(ip - rep[1] as usize + 4), at(ip + 4), bend);
                        enter(ip);
                        sink.push_rep(at(ip), 0, ml - 2, 1);
                        rep.swap(0, 1);
                        ip += ml;
                        anchor = ip;
                    }
                }
            }
        }
        *reps = rep;
        (sink, anchor)
    });
}

/// Copies `len` bytes in `32`-byte chunks, possibly over-copying up to `32 - 1` bytes.
///
/// # Safety
/// `src` must be readable and `dst` writable for `len` rounded up to a multiple of 32 (at
/// least 32) bytes, and each `32`-byte chunk must not overlap its own destination chunk
/// (`dst - src >= 32` or disjoint buffers).
#[inline(always)]
unsafe fn wildcopy32(dst: *mut u8, src: *const u8, len: usize) {
    let mut i: usize = 0;
    // SAFETY: every chunk `i..i + 32` lies in the readable/writable ranges of the contract.
    unsafe {
        loop {
            core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), 32);
            i += 32;
            if i >= len {
                break;
            }
        }
    }
}

/// Copies `len` bytes in `16`-byte chunks, possibly over-copying up to `16 - 1` bytes.
///
/// # Safety
/// `src` must be readable and `dst` writable for `len` rounded up to a multiple of 16 (at
/// least 16) bytes, and each `16`-byte chunk must not overlap its own destination chunk
/// (`dst - src >= 16` or disjoint buffers).
#[inline(always)]
unsafe fn wildcopy16(dst: *mut u8, src: *const u8, len: usize) {
    let mut i: usize = 0;
    // SAFETY: every chunk `i..i + 16` lies in the readable/writable ranges of the contract.
    unsafe {
        loop {
            core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), 16);
            i += 16;
            if i >= len {
                break;
            }
        }
    }
}

/// Copies `len` bytes in `8`-byte chunks, possibly over-copying up to `8 - 1` bytes.
///
/// # Safety
/// `src` must be readable and `dst` writable for `len` rounded up to a multiple of 8 (at
/// least 8) bytes, and each `8`-byte chunk must not overlap its own destination chunk
/// (`dst - src >= 8` or disjoint buffers).
#[inline(always)]
unsafe fn wildcopy8(dst: *mut u8, src: *const u8, len: usize) {
    let mut i: usize = 0;
    // SAFETY: every chunk `i..i + 8` lies in the readable/writable ranges of the contract.
    unsafe {
        loop {
            core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), 8);
            i += 8;
            if i >= len {
                break;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
const PSHUFB_MASKS: [[u8; 16]; 16] = {
    let mut tbl = [[0u8; 16]; 16];
    let mut off = 1usize;
    while off < 16 {
        let start = 16 - off;
        let mut i = 0usize;
        while i < 16 {
            tbl[off][i] = (start + (i % off)) as u8;
            i += 1;
        }
        off += 1;
    }
    tbl
};

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
const PSHUFB_STEP: [usize; 16] = [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];

#[inline(always)]
fn bzhi_u64(x: u64, n: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: guarded by #[cfg(target_feature = "bmi2")].
        unsafe { core::arch::x86_64::_bzhi_u64(x, n) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        x & ((1u64 << n) - 1)
    }
}

#[cold]
#[inline(never)]
fn dec_err<T>(msg: &'static str) -> Result<T> {
    Err(Error::CorruptStream(msg.into()))
}

/// Match copy for `off < 16` without a branch for `len <= 16`; may write up to 15 bytes past
/// `len`.
///
/// # Safety
/// `1 <= off < 16`, `dst - off` is readable up to `dst`, and `dst` is writable, in the same
/// allocation, for `len` rounded up to a multiple of 8 (at least 16) bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_match_near(dst: *mut u8, off: usize, len: usize) {
    // For `off < 8`, where bytes 4..8 and 8..16 come from, relative to `dst - off`: a multiple
    // of `off` behind their destination, and at least a chunk behind it.
    const SRC4: [u8; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
    const SRC8: [u8; 8] = [0, 1, 2, 2, 4, 3, 2, 1];
    // The largest multiple of `off` that is `<= 16`; never below 9, more than a chunk.
    const STEP: [u8; 16] = [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: every chunk is read from bytes before its destination, which are initialized or
    // already written, and written inside the range of the contract; `off` indexes the tables.
    unsafe {
        let src = dst.sub(off);
        if off >= 8 {
            core::ptr::copy_nonoverlapping(src, dst, 8);
            core::ptr::copy_nonoverlapping(src.add(8), dst.add(8), 8);
        } else {
            *dst = *src;
            *dst.add(1) = *src.add(1);
            *dst.add(2) = *src.add(2);
            *dst.add(3) = *src.add(3);
            core::ptr::copy_nonoverlapping(src.add(SRC4[off] as usize), dst.add(4), 4);
            core::ptr::copy_nonoverlapping(src.add(SRC8[off] as usize), dst.add(8), 8);
        }
        if len > 16 {
            let step = *STEP.get_unchecked(off) as usize;
            wildcopy8(dst.add(16), dst.add(16 - step), len - 16);
        }
    }
}

/// LZ match copy of `len` bytes from `dst - off` to `dst` (overlap-aware).
///
/// # Safety
/// `dst_base <= dst - off` with `off >= 1`, `dst_base..dst` initialized, `dst + len <= safe_end`,
/// and `dst_base..safe_end` writable within one allocation. Over-copies are only used when
/// `safe_end - dst` leaves the needed slack.
#[inline(never)]
unsafe fn copy_match(
    dst: *mut u8,
    off: usize,
    len: usize,
    safe_end: *mut u8,
    dst_base: *mut u8,
) {
    // SAFETY: each branch checks its own slack (`avail >= len + 16/32/8`) before chunked
    // over-copies; PSHUFB reads `dst - 16 >= dst_base` (checked) and its mask row `off < 16`;
    // otherwise copies are exact and `dst + len <= safe_end` (contract).
    unsafe {
        let src = dst.sub(off);
        let avail = (safe_end as usize) - (dst as usize);
        if off >= 16 {
            if len <= 16 && avail >= 16 {
                core::ptr::copy_nonoverlapping(src, dst, 16);
                return;
            }
            if off >= 32 && avail >= len + 32 {
                if len <= 32 {
                    core::ptr::copy_nonoverlapping(src, dst, 32);
                } else {
                    wildcopy32(dst, src, len);
                }
                return;
            }
            if avail >= len + 16 {
                wildcopy16(dst, src, len);
                return;
            }
            if len <= off {
                core::ptr::copy_nonoverlapping(src, dst, len);
            } else {
                for i in 0..len {
                    *dst.add(i) = *src.add(i);
                }
            }
            return;
        }
        if off == 1 {
            core::ptr::write_bytes(dst, *src, len);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
        if (dst as usize) - (dst_base as usize) >= 16 && avail >= len + 16 {
            use core::arch::x86_64::*;
            let v = _mm_loadu_si128(dst.sub(16) as *const __m128i);
            let m = _mm_loadu_si128(PSHUFB_MASKS.as_ptr().add(off) as *const __m128i);
            let pat = _mm_shuffle_epi8(v, m);
            _mm_storeu_si128(dst as *mut __m128i, pat);
            if len > 16 {
                let step = *PSHUFB_STEP.get_unchecked(off);
                if step == 16 {
                    let mut i = 16usize;
                    while i < len {
                        _mm_storeu_si128(dst.add(i) as *mut __m128i, pat);
                        i += 16;
                    }
                } else {
                    // step >= 9 >= 8, so copying 8 bytes from dst to dst+step is non-overlapping.
                    wildcopy8(dst.add(step), dst, len - step);
                }
            }
            return;
        }
        if off >= 8 && avail >= len + 8 {
            if len <= 8 {
                core::ptr::copy_nonoverlapping(src, dst, 8);
            } else {
                wildcopy8(dst, src, len);
            }
        } else {
            let _ = dst_base;
            for i in 0..len {
                *dst.add(i) = *src.add(i);
            }
        }
    }
}

/// Decodes one literal-only (`n_seqs == 0`) context-coded UL v7 block with compile-time
/// `PROB_BITS`, chunking fast unguarded rANS steps across `(csend - csp) >> 1`.
///
/// # Safety
/// - `dst <= *out_p <= blk_end_p` lie in one writable allocation, `dst..*out_p` is
///   initialized, and `(blk_end_p - *out_p) == n_lits`.
/// - `r0 >= 1` (either the initial repeat offset or a previously validated match offset).
/// - `ctx_dec` was initialized from `ctx_data` with `ctx_dec.prob_bits == PROB_BITS as u8`
///   and `nctx` valid for `LIT_MODE` (`prev_to_ctx` values `< nctx`, positional width from
///   `pos_sub_params(class_shift & 3)`, or `256 >> class_shift` with `class_shift <= 7`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_lit_only_ctx<const LIT_MODE: u8, const PROB_BITS: u32>(
    dst: *mut u8,
    out_p: &mut *mut u8,
    blk_end_p: *mut u8,
    r0: u32,
    n_lits: usize,
    ctx_dec: &Rans2CtxDecoder<10>,
    ctx_data: &[u8],
    prev_to_ctx: &[u8; 256],
    o2_to_ctx: &[u8; 1024],
    class_shift: u32,
) -> Result<()> {
    let mut op = *out_p;
    if (blk_end_p as usize) - (op as usize) != n_lits {
        return dec_err("block end mismatch");
    }

    let (mut cs0, mut cs1) = if ctx_dec.lane != 0 {
        (ctx_dec.st[1], ctx_dec.st[0])
    } else {
        (ctx_dec.st[0], ctx_dec.st[1])
    };
    let mut csp = ctx_data.as_ptr().wrapping_add(ctx_dec.sp_off);
    let csend = ctx_data.as_ptr().wrapping_add(ctx_dec.send_off);
    if (csend as usize) < (csp as usize) {
        return dec_err("ctx literal stream mismatch");
    }
    let cluts = ctx_dec.luts.as_ptr();
    const RANS_L: u32 = 1u32 << 16;
    let cmask: u32 = (1u32 << PROB_BITS) - 1;
    let class_up = PROB_BITS - class_shift.min(7);
    let class_rows = (0xFFu32 >> class_shift.min(7)) << PROB_BITS;
    let (_, pos_sub_mask, pos_sub_sh, pos_sub_prev_sh) =
        pos_sub_params((class_shift as u8) & 3);

    // SAFETY: Caller contract plus the in-loop `(csend - csp) >= 2 * chunk` check and
    // `rem <= blk_end_p - op` keep every stream load, LUT read, and output store in bounds.
    unsafe {
        macro_rules! decode_row_fast {
            ($row:expr) => {{
                let row: usize = $row;
                let e = *cluts.add(row + (cs0 & cmask) as usize);
                let x = (e >> 20) * (cs0 >> PROB_BITS) + ((e >> 8) & 0xFFF);
                let (x, used) = rans::renorm(x, load_u16_le(csp));
                csp = csp.add(2 * used);
                cs0 = cs1;
                cs1 = x;
                e
            }};
        }

        macro_rules! decode_row_safe {
            ($row:expr) => {{
                let row: usize = $row;
                let e = *cluts.add(row + (cs0 & cmask) as usize);
                let mut x = (e >> 20) * (cs0 >> PROB_BITS) + ((e >> 8) & 0xFFF);
                if x < RANS_L && (csend as usize) - (csp as usize) >= 2 {
                    x = (x << 16) | (load_u16_le(csp) as u32);
                    csp = csp.add(2);
                }
                cs0 = cs1;
                cs1 = x;
                e
            }};
        }

        macro_rules! decode_ctx_fast {
            ($ctx:expr) => {{
                let ctx: usize = $ctx;
                decode_row_fast!(ctx << PROB_BITS) as u8
            }};
        }

        macro_rules! decode_ctx_safe {
            ($ctx:expr) => {{
                let ctx: usize = $ctx;
                decode_row_safe!(ctx << PROB_BITS) as u8
            }};
        }

        let mut rem = n_lits;
        macro_rules! decode_chunked {
            ($fast_step:expr, $safe_step:expr) => {{
                while rem > 0 {
                    let avail_pairs = ((csend as usize) - (csp as usize)) >> 1;
                    if avail_pairs == 0 {
                        while rem > 0 {
                            $safe_step;
                            rem -= 1;
                        }
                        break;
                    }
                    let chunk = rem.min(avail_pairs);
                    for _ in 0..chunk {
                        $fast_step;
                    }
                    rem -= chunk;
                }
            }};
        }

        if LIT_MODE == 2 {
            let mut prev = if op > dst { *op.sub(1) } else { 0 };
            decode_chunked!(
                {
                    let c = decode_ctx_fast!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    *op = c;
                    op = op.add(1);
                    prev = c;
                },
                {
                    let c = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    *op = c;
                    op = op.add(1);
                    prev = c;
                }
            );
        } else if LIT_MODE == 3 {
            let r0_u = r0 as usize;
            let cur_rel = (op as usize) - (dst as usize);
            let mut prev = if op > dst { *op.sub(1) } else { 0 };
            if cur_rel < r0_u {
                let mut pre = rem.min(r0_u - cur_rel);
                rem -= pre;
                while pre > 0 {
                    let c = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    *op = c;
                    op = op.add(1);
                    prev = c;
                    pre -= 1;
                }
            }
            decode_chunked!(
                {
                    let d = decode_ctx_fast!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    let c = d.wrapping_add(*op.sub(r0_u));
                    *op = c;
                    op = op.add(1);
                    prev = c;
                },
                {
                    let d = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    let c = d.wrapping_add(*op.sub(r0_u));
                    *op = c;
                    op = op.add(1);
                    prev = c;
                }
            );
        } else if LIT_MODE == 4 {
            let r0_u = r0 as usize;
            let mut pos_rel = (op as usize) - (dst as usize);
            let mut prev = if op > dst { *op.sub(1) } else { 0 };
            if pos_rel < r0_u {
                let mut pre = rem.min(r0_u - pos_rel);
                rem -= pre;
                while pre > 0 {
                    let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                        | ((prev as usize) >> pos_sub_prev_sh);
                    let c = decode_ctx_safe!(ctx);
                    *op = c;
                    op = op.add(1);
                    pos_rel += 1;
                    prev = c;
                    pre -= 1;
                }
            }
            decode_chunked!(
                {
                    let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                        | ((prev as usize) >> pos_sub_prev_sh);
                    let d = decode_ctx_fast!(ctx);
                    let c = d.wrapping_add(*op.sub(r0_u));
                    *op = c;
                    op = op.add(1);
                    pos_rel += 1;
                    prev = c;
                },
                {
                    let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                        | ((prev as usize) >> pos_sub_prev_sh);
                    let d = decode_ctx_safe!(ctx);
                    let c = d.wrapping_add(*op.sub(r0_u));
                    *op = c;
                    op = op.add(1);
                    pos_rel += 1;
                    prev = c;
                }
            );
        } else if LIT_MODE == 5 {
            let mut pos_rel = (op as usize) - (dst as usize);
            let mut prev = if op > dst { *op.sub(1) } else { 0 };
            decode_chunked!(
                {
                    let ctx = ((pos_rel & 3) << 3) | ((prev as usize) >> 5);
                    let c = decode_ctx_fast!(ctx);
                    *op = c;
                    op = op.add(1);
                    pos_rel += 1;
                    prev = c;
                },
                {
                    let ctx = ((pos_rel & 3) << 3) | ((prev as usize) >> 5);
                    let c = decode_ctx_safe!(ctx);
                    *op = c;
                    op = op.add(1);
                    pos_rel += 1;
                    prev = c;
                }
            );
        } else if LIT_MODE == 6 {
            let mut e = if op > dst { u32::from(*op.sub(1)) } else { 0 };
            decode_chunked!(
                {
                    e = decode_row_fast!(((e << class_up) & class_rows) as usize);
                    *op = e as u8;
                    op = op.add(1);
                },
                {
                    e = decode_row_safe!(((e << class_up) & class_rows) as usize);
                    *op = e as u8;
                    op = op.add(1);
                }
            );
        } else if LIT_MODE == 7 {
            let mut prev1 = if op > dst { *op.sub(1) } else { 0 };
            let prev2 = if (op as usize) - (dst as usize) >= 2 { *op.sub(2) } else { 0 };
            let mut p2_hi = (*PREV2_CLS4.get_unchecked(prev2 as usize) as usize) << 8;
            decode_chunked!(
                {
                    let st = p2_hi | (prev1 as usize);
                    let next_p2_hi = (*PREV2_CLS4.get_unchecked(prev1 as usize) as usize) << 8;
                    let c = decode_ctx_fast!(*o2_to_ctx.get_unchecked(st) as usize);
                    *op = c;
                    op = op.add(1);
                    p2_hi = next_p2_hi;
                    prev1 = c;
                },
                {
                    let st = p2_hi | (prev1 as usize);
                    let next_p2_hi = (*PREV2_CLS4.get_unchecked(prev1 as usize) as usize) << 8;
                    let c = decode_ctx_safe!(*o2_to_ctx.get_unchecked(st) as usize);
                    *op = c;
                    op = op.add(1);
                    p2_hi = next_p2_hi;
                    prev1 = c;
                }
            );
        } else {
            unreachable!();
        }
    }

    if op != blk_end_p {
        return dec_err("block end mismatch");
    }
    if csp != csend {
        return dec_err("ctx literal stream mismatch");
    }
    *out_p = op;
    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_ctx_run_dyn(
    lit_mode: u8,
    dst: *mut u8,
    blk_end_p: *mut u8,
    r0: u32,
    op: &mut *mut u8,
    rem_lits: usize,
    cs0: &mut u32,
    cs1: &mut u32,
    csp: &mut *const u8,
    csend: *const u8,
    cluts: *const u32,
    ctx_pb: u32,
    prev_to_ctx: &[u8; 256],
    o2_to_ctx: &[u8; 1024],
    class_shift: u32,
) -> Result<()> {
    let mut op_p = *op;
    if (blk_end_p as usize) - (op_p as usize) < rem_lits {
        return dec_err("literal overrun");
    }
    if (csend as usize) < (*csp as usize) {
        return dec_err("ctx literal stream mismatch");
    }
    let (mut s0, mut s1, mut cp) = (*cs0, *cs1, *csp);
    const RANS_L: u32 = 1u32 << 16;
    let cmask: u32 = (1u32 << ctx_pb) - 1;
    let class_up = ctx_pb - class_shift.min(7);
    let class_rows = (0xFFu32 >> class_shift.min(7)) << ctx_pb;
    let (_, pos_sub_mask, pos_sub_sh, pos_sub_prev_sh) =
        pos_sub_params((class_shift as u8) & 3);

    unsafe {
        macro_rules! decode_row_fast {
            ($row:expr) => {{
                let row: usize = $row;
                let e = *cluts.add(row + (s0 & cmask) as usize);
                let x = (e >> 20) * (s0 >> ctx_pb) + ((e >> 8) & 0xFFF);
                let (x, used) = rans::renorm(x, load_u16_le(cp));
                cp = cp.add(2 * used);
                s0 = s1;
                s1 = x;
                e
            }};
        }

        macro_rules! decode_row_safe {
            ($row:expr) => {{
                let row: usize = $row;
                let e = *cluts.add(row + (s0 & cmask) as usize);
                let mut x = (e >> 20) * (s0 >> ctx_pb) + ((e >> 8) & 0xFFF);
                if x < RANS_L && (csend as usize) - (cp as usize) >= 2 {
                    x = (x << 16) | (load_u16_le(cp) as u32);
                    cp = cp.add(2);
                }
                s0 = s1;
                s1 = x;
                e
            }};
        }

        macro_rules! decode_ctx_fast {
            ($ctx:expr) => {{
                let ctx: usize = $ctx;
                decode_row_fast!(ctx << ctx_pb) as u8
            }};
        }

        macro_rules! decode_ctx_safe {
            ($ctx:expr) => {{
                let ctx: usize = $ctx;
                decode_row_safe!(ctx << ctx_pb) as u8
            }};
        }

        let mut rem = rem_lits;
        macro_rules! decode_chunked {
            ($fast_step:expr, $safe_step:expr) => {{
                while rem > 0 {
                    let avail_pairs = ((csend as usize) - (cp as usize)) >> 1;
                    if avail_pairs == 0 {
                        while rem > 0 {
                            $safe_step;
                            rem -= 1;
                        }
                        break;
                    }
                    let chunk = rem.min(avail_pairs);
                    for _ in 0..chunk {
                        $fast_step;
                    }
                    rem -= chunk;
                }
            }};
        }

        if lit_mode == 2 {
            let mut prev = if op_p > dst { *op_p.sub(1) } else { 0 };
            decode_chunked!(
                {
                    let c = decode_ctx_fast!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    *op_p = c;
                    op_p = op_p.add(1);
                    prev = c;
                },
                {
                    let c = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    *op_p = c;
                    op_p = op_p.add(1);
                    prev = c;
                }
            );
        } else if lit_mode == 3 {
            let r0_u = r0 as usize;
            if r0_u == 0 {
                return dec_err("match out of bounds");
            }
            let cur_rel = (op_p as usize) - (dst as usize);
            let mut prev = if op_p > dst { *op_p.sub(1) } else { 0 };
            if cur_rel < r0_u {
                let mut pre = rem.min(r0_u - cur_rel);
                rem -= pre;
                while pre > 0 {
                    let c = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    *op_p = c;
                    op_p = op_p.add(1);
                    prev = c;
                    pre -= 1;
                }
            }
            decode_chunked!(
                {
                    let d = decode_ctx_fast!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    let c = d.wrapping_add(*op_p.sub(r0_u));
                    *op_p = c;
                    op_p = op_p.add(1);
                    prev = c;
                },
                {
                    let d = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                    let c = d.wrapping_add(*op_p.sub(r0_u));
                    *op_p = c;
                    op_p = op_p.add(1);
                    prev = c;
                }
            );
        } else if lit_mode == 4 {
            let r0_u = r0 as usize;
            if r0_u == 0 {
                return dec_err("match out of bounds");
            }
            let mut pos_rel = (op_p as usize) - (dst as usize);
            let mut prev = if op_p > dst { *op_p.sub(1) } else { 0 };
            if pos_rel < r0_u {
                let mut pre = rem.min(r0_u - pos_rel);
                rem -= pre;
                while pre > 0 {
                    let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                        | ((prev as usize) >> pos_sub_prev_sh);
                    let c = decode_ctx_safe!(ctx);
                    *op_p = c;
                    op_p = op_p.add(1);
                    pos_rel += 1;
                    prev = c;
                    pre -= 1;
                }
            }
            decode_chunked!(
                {
                    let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                        | ((prev as usize) >> pos_sub_prev_sh);
                    let d = decode_ctx_fast!(ctx);
                    let c = d.wrapping_add(*op_p.sub(r0_u));
                    *op_p = c;
                    op_p = op_p.add(1);
                    pos_rel += 1;
                    prev = c;
                },
                {
                    let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                        | ((prev as usize) >> pos_sub_prev_sh);
                    let d = decode_ctx_safe!(ctx);
                    let c = d.wrapping_add(*op_p.sub(r0_u));
                    *op_p = c;
                    op_p = op_p.add(1);
                    pos_rel += 1;
                    prev = c;
                }
            );
        } else if lit_mode == 5 {
            let mut pos_rel = (op_p as usize) - (dst as usize);
            let mut prev = if op_p > dst { *op_p.sub(1) } else { 0 };
            decode_chunked!(
                {
                    let ctx = ((pos_rel & 3) << 3) | ((prev as usize) >> 5);
                    let c = decode_ctx_fast!(ctx);
                    *op_p = c;
                    op_p = op_p.add(1);
                    pos_rel += 1;
                    prev = c;
                },
                {
                    let ctx = ((pos_rel & 3) << 3) | ((prev as usize) >> 5);
                    let c = decode_ctx_safe!(ctx);
                    *op_p = c;
                    op_p = op_p.add(1);
                    pos_rel += 1;
                    prev = c;
                }
            );
        } else if lit_mode == 6 {
            let mut e = if op_p > dst { u32::from(*op_p.sub(1)) } else { 0 };
            decode_chunked!(
                {
                    e = decode_row_fast!(((e << class_up) & class_rows) as usize);
                    *op_p = e as u8;
                    op_p = op_p.add(1);
                },
                {
                    e = decode_row_safe!(((e << class_up) & class_rows) as usize);
                    *op_p = e as u8;
                    op_p = op_p.add(1);
                }
            );
        } else if lit_mode == 7 {
            let mut prev1 = if op_p > dst { *op_p.sub(1) } else { 0 };
            let prev2 = if (op_p as usize) - (dst as usize) >= 2 { *op_p.sub(2) } else { 0 };
            let mut p2_hi = (*PREV2_CLS4.get_unchecked(prev2 as usize) as usize) << 8;
            decode_chunked!(
                {
                    let st = p2_hi | (prev1 as usize);
                    let next_p2_hi = (*PREV2_CLS4.get_unchecked(prev1 as usize) as usize) << 8;
                    let c = decode_ctx_fast!(*o2_to_ctx.get_unchecked(st) as usize);
                    *op_p = c;
                    op_p = op_p.add(1);
                    p2_hi = next_p2_hi;
                    prev1 = c;
                },
                {
                    let st = p2_hi | (prev1 as usize);
                    let next_p2_hi = (*PREV2_CLS4.get_unchecked(prev1 as usize) as usize) << 8;
                    let c = decode_ctx_safe!(*o2_to_ctx.get_unchecked(st) as usize);
                    *op_p = c;
                    op_p = op_p.add(1);
                    p2_hi = next_p2_hi;
                    prev1 = c;
                }
            );
        } else {
            return dec_err("invalid block mode key");
        }
    }

    *op = op_p;
    *cs0 = s0;
    *cs1 = s1;
    *csp = cp;
    Ok(())
}

/// Decodes one literal-only (`n_seqs == 0`) high-precision (`prob_bits` 11/12) context-coded
/// UL v7 block for modes that share the dynamic runtime dispatcher.
///
/// # Safety
/// Same invariants as [`decode_lit_only_ctx`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_lit_only_ctx_dyn(
    lit_mode: u8,
    dst: *mut u8,
    out_p: &mut *mut u8,
    blk_end_p: *mut u8,
    r0: u32,
    n_lits: usize,
    ctx_dec: &Rans2CtxDecoder<10>,
    ctx_data: &[u8],
    prev_to_ctx: &[u8; 256],
    o2_to_ctx: &[u8; 1024],
    class_shift: u32,
) -> Result<()> {
    let mut op = *out_p;
    if (blk_end_p as usize) - (op as usize) != n_lits {
        return dec_err("block end mismatch");
    }
    let (mut cs0, mut cs1) = if ctx_dec.lane != 0 {
        (ctx_dec.st[1], ctx_dec.st[0])
    } else {
        (ctx_dec.st[0], ctx_dec.st[1])
    };
    let mut csp = ctx_data.as_ptr().wrapping_add(ctx_dec.sp_off);
    let csend = ctx_data.as_ptr().wrapping_add(ctx_dec.send_off);
    let ctx_pb = u32::from(ctx_dec.prob_bits);
    if !(10..=12).contains(&ctx_pb) {
        return dec_err("invalid block mode key");
    }
    // SAFETY: Caller contract plus `(blk_end_p - op) == n_lits` and `decode_ctx_run_dyn` checks.
    unsafe {
        decode_ctx_run_dyn(
            lit_mode, dst, blk_end_p, r0, &mut op, n_lits, &mut cs0, &mut cs1, &mut csp, csend,
            ctx_dec.luts.as_ptr(), ctx_pb, prev_to_ctx, o2_to_ctx, class_shift,
        )?;
    }
    if op != blk_end_p {
        return dec_err("block end mismatch");
    }
    if csp != csend {
        return dec_err("ctx literal stream mismatch");
    }
    *out_p = op;
    Ok(())
}

/// Decodes the first `need` literals of a literal-only (`n_seqs == 0`) context-coded block,
/// at any `prob_bits`, for a prefix decode that stops inside the block.
///
/// # Safety
/// Same invariants as [`decode_lit_only_ctx`], except that `need <= blk_end_p - *out_p`
/// replaces `n_lits == blk_end_p - *out_p`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_lit_only_ctx_prefix(
    lit_mode: u8,
    dst: *mut u8,
    out_p: &mut *mut u8,
    blk_end_p: *mut u8,
    r0: u32,
    need: usize,
    ctx_dec: &Rans2CtxDecoder<10>,
    ctx_data: &[u8],
    prev_to_ctx: &[u8; 256],
    o2_to_ctx: &[u8; 1024],
    class_shift: u32,
) -> Result<()> {
    let (mut cs0, mut cs1) = if ctx_dec.lane != 0 {
        (ctx_dec.st[1], ctx_dec.st[0])
    } else {
        (ctx_dec.st[0], ctx_dec.st[1])
    };
    let mut csp = ctx_data.as_ptr().wrapping_add(ctx_dec.sp_off);
    let csend = ctx_data.as_ptr().wrapping_add(ctx_dec.send_off);
    let ctx_pb = u32::from(ctx_dec.prob_bits);
    if !(10..=12).contains(&ctx_pb) {
        return dec_err("invalid block mode key");
    }
    // SAFETY: Caller contract; `decode_ctx_run_dyn` checks `need <= blk_end_p - op` and the
    // stream bounds.
    unsafe {
        decode_ctx_run_dyn(
            lit_mode, dst, blk_end_p, r0, out_p, need, &mut cs0, &mut cs1, &mut csp, csend,
            ctx_dec.luts.as_ptr(), ctx_pb, prev_to_ctx, o2_to_ctx, class_shift,
        )
    }
}

/// Batched sequence decode for blocks with raw literals, order-0 tokens and no `align4`.
///
/// What limits a loop that decodes and copies one sequence at a time is mispredicted branches
/// (escaped length or not, repeat or new offset, short or long copy), so a batch goes through
/// narrow passes with almost none, then through the copies. All bounds are checked once per
/// batch, before anything of it is committed. From the first batch that fails a check (the end
/// of the block is too near, or the stream is corrupt) the loops of [`decode_block_loop`] take
/// over: they check every sequence, and report what is wrong.
#[cfg(target_arch = "x86_64")]
mod seq_batch {
    use super::{LEN_TABLES, OFF_TABLES, TOK_LUT, copy_match_near, load_u64_le, wildcopy16};
    use core::arch::x86_64::*;

    /// Sequences per batch.
    pub(super) const BATCH: usize = 64;

    /// Extra-bit bytes a batch can touch: `<= 20 + 20 + 30` bits per sequence, then one load.
    const BATCH_EB: usize = BATCH * 9 + 16;

    /// Positions in the streams and in the output, between two sequences.
    pub(super) struct State {
        pub(super) seqs_rem: usize,
        pub(super) tp: *const u8,
        pub(super) lp: *const u8,
        pub(super) ell_p: *const u8,
        pub(super) eml_p: *const u8,
        pub(super) osp: [*const u8; 4],
        pub(super) br_p: *const u8,
        pub(super) bit_pos: u32,
        pub(super) op: *mut u8,
        pub(super) rep: [u32; 4],
    }

    /// The start of the output and the ends of everything [`State`] walks.
    pub(super) struct Limits {
        pub(super) dst: *mut u8,
        pub(super) blk_end: *mut u8,
        pub(super) lp_end: *const u8,
        pub(super) ell_end: *const u8,
        pub(super) eml_end: *const u8,
        pub(super) osp_end: [*const u8; 4],
        pub(super) br_end: *const u8,
    }

    /// Values with extra bits, by slot or code: `base + (bits & mask)`, and how many bits.
    struct Fields {
        base_mask: [(u32, u32); 64],
        ebits: [u8; 64],
    }

    const OFFSETS: Fields = {
        let mut f = Fields { base_mask: [(0, 0); 64], ebits: [0; 64] };
        let mut s = 0;
        while s < 64 {
            let e = OFF_TABLES[s];
            f.base_mask[s] = (e.base, (1u32 << e.ebits) - 1);
            f.ebits[s] = e.ebits as u8;
            s += 1;
        }
        f
    };

    /// Lengths by code: a length without extra bits is its own code, an escaped one has the
    /// code `slot + add`, where `add` is the shortest escaped length (slots `< 8` are exact).
    const fn length_codes(add: usize) -> Fields {
        let mut f = Fields { base_mask: [(0, 0); 64], ebits: [0; 64] };
        let mut c = 0;
        while c < 64 {
            f.base_mask[c] = (c as u32, 0);
            if c >= add + 8 && c < add + 48 {
                let ebits = LEN_TABLES.ebits[c - add];
                f.base_mask[c] = (add as u32 + LEN_TABLES.base[c - add], (1u32 << ebits) - 1);
                f.ebits[c] = ebits;
            }
            c += 1;
        }
        f
    }
    const LL_ADD: u8 = 3;
    const ML_ADD: u8 = 13;
    const LL: Fields = length_codes(LL_ADD as usize);
    const ML: Fields = length_codes(ML_ADD as usize);

    /// Source of each history entry, newest first, when repeat `t` moves to the front.
    const TO_FRONT: [[u8; 4]; 4] = [[0, 1, 2, 3], [1, 0, 2, 3], [2, 0, 1, 3], [3, 0, 1, 2]];

    #[repr(C, align(16))]
    struct Bytes([u8; BATCH]);
    #[repr(C, align(16))]
    struct Words([u32; BATCH]);

    /// Runs [`decode`] on the positions of [`super::decode_block_loop`] and returns the newest
    /// offset.
    ///
    /// They are separate variables there, and `r0` is not borrowed, so that this call leaves
    /// the machine code of the loops for the other block modes exactly as it was.
    ///
    /// # Safety
    /// The contract of [`decode`].
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn advance(
        lim: &Limits, seqs_rem: &mut usize, tp: &mut *const u8, lp: &mut *const u8,
        ell_p: &mut *const u8, eml_p: &mut *const u8, osp: &mut [*const u8; 4],
        br_p: &mut *const u8, bit_pos: &mut u32, op: &mut *mut u8, r0: u32, r1: &mut u32,
        r2: &mut u32, r3: &mut u32,
    ) -> u32 {
        let mut st = State {
            seqs_rem: *seqs_rem, tp: *tp, lp: *lp, ell_p: *ell_p, eml_p: *eml_p, osp: *osp,
            br_p: *br_p, bit_pos: *bit_pos, op: *op, rep: [r0, *r1, *r2, *r3],
        };
        // SAFETY: the caller's contract.
        unsafe { decode(&mut st, lim) };
        let r0;
        State {
            seqs_rem: *seqs_rem, tp: *tp, lp: *lp, ell_p: *ell_p, eml_p: *eml_p, osp: *osp,
            br_p: *br_p, bit_pos: *bit_pos, op: *op, rep: [r0, *r1, *r2, *r3],
        } = st;
        r0
    }

    /// Decodes whole batches for as long as they pass the checks.
    ///
    /// # Safety
    /// The contract of [`super::decode_block_loop`], for a block with raw literals, order-0
    /// tokens, no `align4` and no prefix stop. `st` and `lim` are its positions, each one at or
    /// before its end.
    #[inline(never)]
    pub(super) unsafe fn decode(st: &mut State, lim: &Limits) {
        // Lengths: codes until pass 4, then values capped to 255, with the full ones in `*32`.
        let (mut ll8, mut ml8) = (Bytes([0; BATCH]), Bytes([0; BATCH]));
        let (mut ll32, mut ml32) = ([0u32; BATCH], [0u32; BATCH]);
        // Extra bits of both lengths; offset stream (4.. for a repeat); -1 for a new offset.
        let mut len_bits = Bytes([0; BATCH]);
        let mut os_idx = Bytes([0; BATCH]);
        let mut is_new = Bytes([0; BATCH]);
        let mut offs = Words([0; BATCH]);
        // Where the extra bits of each sequence start.
        let mut bit_at = [0u32; BATCH + 1];
        // Offset history, oldest first: four entries, then the new offsets of the batch.
        let mut hist = [0u32; BATCH + 5];
        // The "slots" of repeats: slot 0 has no extra bits.
        let zeros = [0u8; BATCH];
        let mut eb_tail = [0u8; 2 * BATCH_EB];
        let mut in_tail = false;
        let (mut br_p, mut br_end) = (st.br_p, lim.br_end);

        // SAFETY:
        // - `BATCH` tokens are left. Length slots are counted against their stream before they
        //   are read. Half a batch reads at most 32 slots of an offset stream, from a position
        //   at or before its end: covered by the 32 bytes of padding.
        // - A batch reads less than `BATCH_EB` bytes from `br_p`: inside the stream, or inside
        //   `eb_tail`, where `br_p` is less than `BATCH_EB` bytes from the start.
        // - Slots are below their alphabets (48 for lengths, 64 for offsets), so slots and codes
        //   index 64-entry tables. Bit indices are below `BATCH`. `newest` is at most
        //   `BATCH + 3` once all offsets are read, and `hist[newest + 1]` is written before
        //   `newest` moves there.
        // - The copies start after the checks of pass 5: `1 <= off <= op - dst` for all matches,
        //   literals inside `lp..lp_end` (over-reads of 15 bytes, in the 528 of padding), and
        //   an output that ends 64 bytes before `blk_end` (over-writes of at most 31 bytes).
        unsafe {
            let splat = |x: u8| _mm_set1_epi8(x as i8);
            let load = |a: &Bytes, h: usize| _mm_load_si128(a.0.as_ptr().add(16 * h).cast());
            let store = |a: &mut Bytes, h: usize, v: __m128i| {
                _mm_store_si128(a.0.as_mut_ptr().add(16 * h).cast(), v)
            };
            let bits = |v: __m128i, h: usize| (_mm_movemask_epi8(v) as u32 as u64) << (16 * h);
            let zero = _mm_setzero_si128();

            'batch: while st.seqs_rem >= BATCH {
                let left = (br_end as usize) - (br_p as usize);
                if left < BATCH_EB && !in_tail {
                    // The last extra bits: from a copy with zeros behind it.
                    core::ptr::copy_nonoverlapping(br_p, eb_tail.as_mut_ptr(), left);
                    br_p = eb_tail.as_ptr();
                    br_end = br_p.add(left);
                    in_tail = true;
                }

                // 1. Tokens: `48 * otype + 4 * mlc + llc`, or `240 + llc` for a short repeat.
                let (mut ell_m, mut eml_m, mut new_m, mut mtf_m) = (0u64, 0u64, 0u64, 0u64);
                for h in 0..BATCH / 16 {
                    let tok = _mm_loadu_si128(st.tp.add(16 * h).cast());
                    let ge = |k: u8| _mm_cmpeq_epi8(_mm_max_epu8(tok, splat(k)), tok);
                    let (ge_rep1, ge_new, short) = (ge(48), ge(192), ge(240));
                    let new = _mm_andnot_si128(short, ge_new);
                    let ll = _mm_and_si128(tok, splat(3));
                    // `tok % 48`: each `min` keeps the subtraction where it does not wrap.
                    let r = _mm_min_epu8(tok, _mm_sub_epi8(tok, splat(192)));
                    let r = _mm_min_epu8(r, _mm_sub_epi8(r, splat(96)));
                    let r = _mm_min_epu8(r, _mm_sub_epi8(r, splat(48)));
                    let mlc = _mm_and_si128(_mm_srli_epi16(r, 2), splat(63));
                    // `mlc + 2`, and 1 for a short repeat.
                    let ml = _mm_add_epi8(_mm_add_epi8(mlc, splat(2)), short);
                    ell_m |= bits(_mm_cmpeq_epi8(ll, splat(3)), h);
                    eml_m |= bits(_mm_cmpeq_epi8(mlc, splat(11)), h);
                    new_m |= bits(new, h);
                    mtf_m |= bits(_mm_andnot_si128(ge_new, ge_rep1), h);
                    let ls = _mm_min_epu8(mlc, splat(3));
                    store(&mut ll8, h, ll);
                    store(&mut ml8, h, ml);
                    store(&mut is_new, h, new);
                    store(&mut os_idx, h, _mm_or_si128(ls, _mm_andnot_si128(new, splat(4))));
                }

                // 2. Escaped lengths. Those with extra bits wait for pass 4.
                let (mut ell_p, mut eml_p) = (st.ell_p, st.eml_p);
                if ell_m.count_ones() as usize > (lim.ell_end as usize) - (ell_p as usize)
                    || eml_m.count_ones() as usize > (lim.eml_end as usize) - (eml_p as usize)
                {
                    break;
                }
                while ell_m != 0 {
                    *ll8.0.get_unchecked_mut(ell_m.trailing_zeros() as usize) = *ell_p + LL_ADD;
                    ell_p = ell_p.add(1);
                    ell_m &= ell_m - 1;
                }
                while eml_m != 0 {
                    *ml8.0.get_unchecked_mut(eml_m.trailing_zeros() as usize) = *eml_p + ML_ADD;
                    eml_p = eml_p.add(1);
                    eml_m &= eml_m - 1;
                }
                let mut long_m = 0u64;
                for h in 0..BATCH / 16 {
                    // `(slot - 6) >> 1` bits, none below slot 8.
                    let ebits = |code: __m128i, add: u8| {
                        let x = _mm_subs_epu8(code, splat(add + 6));
                        _mm_and_si128(_mm_srli_epi16(x, 1), splat(127))
                    };
                    let n =
                        _mm_add_epi8(ebits(load(&ll8, h), LL_ADD), ebits(load(&ml8, h), ML_ADD));
                    long_m |= bits(_mm_cmpgt_epi8(n, zero), h);
                    store(&mut len_bits, h, n);
                }

                // 3. Offsets, in stream order. Each new one is appended to the history.
                let [o0, o1, o2, o3] = st.osp;
                let z = zeros.as_ptr();
                let mut osp = [o0, o1, o2, o3, z, z, z, z];
                let [r0, r1, r2, r3] = st.rep;
                hist[..4].copy_from_slice(&[r3, r2, r1, r0]);
                let mut newest = 3usize;
                let mut bit = st.bit_pos as usize;
                bit_at[0] = bit as u32;
                for half in [0..BATCH / 2, BATCH / 2..BATCH] {
                    for i in half {
                        let p = osp.get_unchecked_mut(os_idx.0[i] as usize);
                        let slot = **p as usize;
                        *p = p.add(1);
                        bit += len_bits.0[i] as usize;
                        let acc = load_u64_le(br_p.add(bit >> 3)) >> (bit & 7);
                        bit += *OFFSETS.ebits.get_unchecked(slot) as usize;
                        bit_at[i + 1] = bit as u32;
                        let (base, mask) = *OFFSETS.base_mask.get_unchecked(slot);
                        *hist.get_unchecked_mut(newest + 1) = base.wrapping_add(acc as u32 & mask);
                        newest = newest.wrapping_sub(is_new.0[i] as i8 as usize);
                        offs.0[i] = *hist.get_unchecked(newest);
                    }
                    if osp[0] > lim.osp_end[0]
                        || osp[1] > lim.osp_end[1]
                        || osp[2] > lim.osp_end[2]
                        || osp[3] > lim.osp_end[3]
                    {
                        break 'batch;
                    }
                }
                if mtf_m != 0 {
                    // Repeats 1..=3 reorder the history as it is at their place in the batch.
                    // Repeats of the newest offset right after them see the result (the
                    // addition carries through these runs, which clears them).
                    let rep0 = !(new_m | mtf_m);
                    let mut m = mtf_m | (rep0 & !rep0.wrapping_add(mtf_m << 1));
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let otype = (*TOK_LUT.get_unchecked(*st.tp.add(i) as usize) >> 6) & 3;
                        let from = TO_FRONT[otype as usize];
                        let at = 3 + (new_m & ((1u64 << i) - 1)).count_ones() as usize;
                        let h = hist.as_mut_ptr().add(at);
                        let r = from.map(|k| *h.sub(k as usize));
                        for (k, &off) in r.iter().enumerate() {
                            *h.sub(k) = off;
                        }
                        *offs.0.get_unchecked_mut(i) = r[0];
                    }
                }

                // 4. Lengths with extra bits, then the sums.
                let (mut sum_ll, mut sum_ml) = (0usize, 0usize);
                while long_m != 0 {
                    let i = long_m.trailing_zeros() as usize;
                    long_m &= long_m - 1;
                    let at = *bit_at.get_unchecked(i) as usize;
                    let acc = load_u64_le(br_p.add(at >> 3)) >> (at & 7);
                    let (l8, m8) = (ll8.0.get_unchecked_mut(i), ml8.0.get_unchecked_mut(i));
                    let (lc, mc) = ((*l8 & 63) as usize, (*m8 & 63) as usize);
                    let ((lb, lm), (mb, mm)) = (LL.base_mask[lc], ML.base_mask[mc]);
                    let ll = lb + (acc as u32 & lm);
                    let ml = mb + ((acc >> LL.ebits[lc]) as u32 & mm);
                    *ll32.get_unchecked_mut(i) = ll;
                    *ml32.get_unchecked_mut(i) = ml;
                    *l8 = ll.min(255) as u8;
                    *m8 = ml.min(255) as u8;
                    sum_ll += (ll - ll.min(255)) as usize;
                    sum_ml += (ml - ml.min(255)) as usize;
                }
                let sum = |a: &Bytes| {
                    let mut s = zero;
                    for h in 0..BATCH / 16 {
                        s = _mm_add_epi64(s, _mm_sad_epu8(load(a, h), zero));
                    }
                    _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))) as usize
                };
                sum_ll += sum(&ll8);
                sum_ml += sum(&ml8);

                // 5. The checks. First `off - 1 < op - dst` for all offsets, with the `op` of the
                // start of the batch; the sign flips make the comparison unsigned.
                let room = ((st.op as usize) - (lim.dst as usize)).min(u32::MAX as usize) as u32;
                let sign = _mm_set1_epi32(i32::MIN);
                let room = _mm_xor_si128(_mm_set1_epi32(room as i32), sign);
                let mut in_room = _mm_set1_epi32(-1);
                for i in (0..BATCH).step_by(4) {
                    let off = _mm_load_si128(offs.0.as_ptr().add(i).cast());
                    let off = _mm_xor_si128(_mm_add_epi32(off, _mm_set1_epi32(-1)), sign);
                    in_room = _mm_and_si128(in_room, _mm_cmpgt_epi32(room, off));
                }
                if _mm_movemask_epi8(in_room) != 0xFFFF {
                    // Near the start of a chunk, a match can reach back further than that and
                    // be valid: check each one at its own place.
                    let len = |short: u8, full: u32| match short {
                        255 => full as usize,
                        _ => short as usize,
                    };
                    let mut at = (st.op as usize) - (lim.dst as usize);
                    for i in 0..BATCH {
                        at += len(ll8.0[i], ll32[i]);
                        if offs.0[i].wrapping_sub(1) >= at.min(u32::MAX as usize) as u32 {
                            break 'batch;
                        }
                        at += len(ml8.0[i], ml32[i]);
                    }
                }
                if sum_ll > (lim.lp_end as usize) - (st.lp as usize)
                    || sum_ll + sum_ml + 64 > (lim.blk_end as usize) - (st.op as usize)
                    || bit > 8 * ((br_end as usize) - (br_p as usize))
                {
                    break;
                }
                st.seqs_rem -= BATCH;
                st.tp = st.tp.add(BATCH);
                st.ell_p = ell_p;
                st.eml_p = eml_p;
                st.osp = [osp[0], osp[1], osp[2], osp[3]];
                st.rep = [hist[newest], hist[newest - 1], hist[newest - 2], hist[newest - 3]];
                br_p = br_p.add(bit >> 3);
                st.bit_pos = (bit & 7) as u32;

                // 6. Copies: 16 literal and 32 match bytes, and loops for the few longer ones.
                let (mut op, mut lp) = (st.op, st.lp);
                for i in 0..BATCH {
                    let (mut ll, mut ml) = (ll8.0[i] as usize, ml8.0[i] as usize);
                    let off = offs.0[i] as usize;
                    core::ptr::copy_nonoverlapping(lp, op, 16);
                    if ll > 16 {
                        if ll == 255 {
                            ll = ll32[i] as usize;
                        }
                        wildcopy16(op.add(16), lp.add(16), ll - 16);
                    }
                    op = op.add(ll);
                    lp = lp.add(ll);
                    if off >= 16 {
                        let src = op.sub(off);
                        core::ptr::copy_nonoverlapping(src, op, 16);
                        core::ptr::copy_nonoverlapping(src.add(16), op.add(16), 16);
                        if ml > 32 {
                            if ml == 255 {
                                ml = ml32[i] as usize;
                            }
                            wildcopy16(op.add(32), src.add(32), ml - 32);
                        }
                    } else {
                        if ml == 255 {
                            ml = ml32[i] as usize;
                        }
                        copy_match_near(op, off, ml);
                    }
                    op = op.add(ml);
                }
                (st.op, st.lp) = (op, lp);
            }
            // Out of `eb_tail`, back to the stream.
            st.br_p = lim.br_end.sub((br_end as usize) - (br_p as usize));
        }
    }
}

/// Decodes one UL v7 block's token/literal/offset streams into `[*out_p, blk_end_p)`.
///
/// Specialized at compile time by `LIT_MODE` (`0..=7`), `HAS_ALIGN4` (`0` = false, `1` = true,
/// `2` = runtime `has_align4`), `TOK_MODE` (`0` = order-0, `1` = `tok_pos4`, `2` = `tok_prev`),
/// and `CTX_PB` (`10`, `11`, or `12`).
///
/// All data-dependent bounds (match distances, output/literal/stream overruns) are checked
/// and reported as `Err`; the unchecked fast paths rely only on the caller-provided layout.
///
/// # Safety
/// - `dst <= *out_p <= blk_end_p` lie in one writable allocation, and `dst..*out_p` is
///   initialized (match sources never precede `dst`).
/// - Padding: `lits.len() >= n_lits + 528` when `LIT_MODE <= 1`; `off_slots[i].len() >=
///   n_offs[i] + 34` when `n_seqs > 0`; `align4.len() >= n_a4 + 32` when `has_align4`; `extra_ll.len() >=
///   ell_sz + 32`; `extra_ml.len() >= eml_sz + 32`; `tok_slices[c].len() == n_tok_ctx[c] + 33`
///   for the active contexts when `TOK_MODE != 0`; all padding bytes but the last of each
///   `tok_slices[c]` are zero.
/// - Stream symbols are below their rANS alphabets (`extra_ll`/`extra_ml` < 48, `off_slots`
///   < 64, `align4` < 16), as produced by `rans4_decode` with those `nsym`.
/// - When `LIT_MODE >= 2`, `ctx_dec` was initialized from `ctx_data` with `prob_bits == CTX_PB`
///   and `nctx` = `k + 1` (modes 2/3, and every `prev_to_ctx` value `<= k`), 16/32/64 (mode 4),
///   32 (mode 5), `256 >> class_shift` (mode 6, `class_shift <= 7`), or `16/32/64` (mode 7,
///   every `o2_to_ctx` value `< nctx`).
/// - `*out_p <= stop_p <= blk_end_p`. With `stop_p < blk_end_p` (a prefix decode that ends in
///   this block), the streams may hold only the symbols that the output up to `stop_p` needs
///   (`n_seqs`, `n_lits`, ... are then those counts): decoding takes the checked path only and
///   returns once `*out_p >= stop_p`, without the end-of-block checks.
#[inline(never)]
#[allow(clippy::too_many_arguments)] // Hot decode kernel; args are the per-block stream views.
// The trailing `emit_lits!(last_ll)` updates the tracked last bytes, which nothing reads after.
#[allow(unused_assignments)]
unsafe fn decode_block_loop<
    const LIT_MODE: u8,
    const HAS_ALIGN4: u8,
    const TOK_MODE: u8,
    const CTX_PB: u32,
>(
    has_align4: bool,
    dst: *mut u8,
    out_p: &mut *mut u8,
    blk_end_p: *mut u8,
    stop_p: *mut u8,
    rep: &mut [u32; 4],
    n_seqs: usize,
    tokens: &[u8],
    tok_slices: &[&[u8]; 8],
    n_tok_ctx: [usize; 8],
    tok_prev_map: &[u8; 256],
    lits: &[u8],
    n_lits: usize,
    ctx_dec: &Rans2CtxDecoder<10>,
    ctx_data: &[u8],
    prev_to_ctx: &[u8; 256],
    o2_to_ctx: &[u8; 1024],
    class_shift: u32,
    off_slots: &[&[u8]; 4],
    n_offs: [usize; 4],
    align4: &[u8],
    n_a4: usize,
    extra_ll: &[u8],
    ell_sz: usize,
    extra_ml: &[u8],
    eml_sz: usize,
    eb_slice: &[u8],
    last_ll: u32,
) -> Result<()> {
    let use_align4 = if HAS_ALIGN4 == 0 {
        false
    } else if HAS_ALIGN4 == 1 {
        true
    } else {
        has_align4
    };
    let mut op = *out_p;
    let mut r0 = rep[0];
    let mut r1 = rep[1];
    let mut r2 = rep[2];
    let mut r3 = rep[3];

    // Stream end pointers use safe `wrapping_add`: for unused streams (e.g. `lits` is empty when
    // LIT_MODE >= 2, `align4` when !use_align4) the counts may exceed the slice, and an
    // in-bounds `add` would be UB even though these pointers are then only compared.
    let mut lp = lits.as_ptr();
    let lp_end = lp.wrapping_add(n_lits);
    let mut tp = tokens.as_ptr();
    let mut tp8: [*const u8; 8] = core::array::from_fn(|i| tok_slices[i].as_ptr());
    // `wrapping_add`: when `TOK_MODE == 0`, `tok_slices` are empty.
    let tp8_end: [*const u8; 8] = core::array::from_fn(|i| tp8[i].wrapping_add(n_tok_ctx[i]));
    let mut seqs_rem = n_seqs;

    let mut osp = [
        off_slots[0].as_ptr(),
        off_slots[1].as_ptr(),
        off_slots[2].as_ptr(),
        off_slots[3].as_ptr(),
    ];
    let osp_end = [
        osp[0].wrapping_add(n_offs[0]),
        osp[1].wrapping_add(n_offs[1]),
        osp[2].wrapping_add(n_offs[2]),
        osp[3].wrapping_add(n_offs[3]),
    ];
    let mut a4p = align4.as_ptr();
    let a4p_end = a4p.wrapping_add(n_a4);
    let mut ell_p = extra_ll.as_ptr();
    let ell_end = ell_p.wrapping_add(ell_sz);
    let mut eml_p = extra_ml.as_ptr();
    let eml_end = eml_p.wrapping_add(eml_sz);

    let mut br_p = eb_slice.as_ptr();
    let br_end = eb_slice.as_ptr_range().end;

    // Register-hoisted 2-way context rANS state.
    let (mut cs0, mut cs1) = if ctx_dec.lane != 0 {
        (ctx_dec.st[1], ctx_dec.st[0])
    } else {
        (ctx_dec.st[0], ctx_dec.st[1])
    };
    // `wrapping_add`: when LIT_MODE <= 1 `ctx_dec` may hold offsets from an earlier block's
    // `ctx_data`; these pointers are then never dereferenced.
    let mut csp = ctx_data.as_ptr().wrapping_add(ctx_dec.sp_off);
    let csend = ctx_data.as_ptr().wrapping_add(ctx_dec.send_off);
    if LIT_MODE >= 2 && (csend as usize) < (csp as usize) {
        return dec_err("ctx literal stream mismatch");
    }
    let cluts = ctx_dec.luts.as_ptr();
    let cmask: u32 = (1u32 << CTX_PB) - 1;
    const RANS_L: u32 = 1u32 << 16;

    // Mode 6: the table row of the class of a byte `b` starts at `(b >> class_shift) << CTX_PB`,
    // taken here as one shift and one mask of the last table entry, whose low byte is `b`.
    let class_up = CTX_PB - class_shift.min(7);
    let class_rows = (0xFFu32 >> class_shift.min(7)) << CTX_PB;
    // Mode 4 reuses `class_shift` to carry `sub_cfg` (0..=3 from `blk_flags` bits 5..6).
    let (_, pos_sub_mask, pos_sub_sh, pos_sub_prev_sh) =
        pos_sub_params((class_shift as u8) & 3);

    // Keep the most recent 1 (and for Order-2 literals, 2) decoded output bytes in registers so
    // `tok_prev` (`TOK_MODE == 2`) and context literals (`LIT_MODE >= 2`) never incur x86
    // partial store-to-load forwarding stalls reading `*op.sub(1)` right after 16/32B copies.
    let track_b1: bool = TOK_MODE == 2 || LIT_MODE >= 2;
    let track_b2: bool = LIT_MODE == 7;
    // SAFETY: `dst..op` is initialized by the caller contract.
    let mut last_b: u8 = if track_b1 && op > dst { unsafe { *op.sub(1) } } else { 0 };
    let mut last_b2: u8 = if track_b2 && (op as usize) - (dst as usize) >= 2 {
        unsafe { *op.sub(2) }
    } else {
        0
    };

    // A prefix decode that ends in this block: checked path only, stop at `stop_p`.
    let prefix_stop = stop_p < blk_end_p;
    let mut stopped = false;

    // Both take the start of a table row and return the table entry; its low byte is the
    // decoded symbol.
    macro_rules! decode_row_fast {
        ($row:expr) => {{
            let row: usize = $row;
            let e = *cluts.add(row + (cs0 & cmask) as usize);
            let x = (e >> 20) * (cs0 >> CTX_PB) + ((e >> 8) & 0xFFF);
            // Branchless renormalization: the state is next used two symbols later, so the
            // select stays off the critical path, while a branch on `x < RANS_L`
            // mispredicts on a large share of the symbols.
            let (x, used) = rans::renorm(x, load_u16_le(csp));
            csp = csp.add(2 * used);
            cs0 = cs1;
            cs1 = x;
            e
        }};
    }

    macro_rules! decode_row_safe {
        ($row:expr) => {{
            let row: usize = $row;
            let e = *cluts.add(row + (cs0 & cmask) as usize);
            let mut x = (e >> 20) * (cs0 >> CTX_PB) + ((e >> 8) & 0xFFF);
            if x < RANS_L && (csend as usize) - (csp as usize) >= 2 {
                x = (x << 16) | (load_u16_le(csp) as u32);
                csp = csp.add(2);
            }
            cs0 = cs1;
            cs1 = x;
            e
        }};
    }

    macro_rules! decode_ctx_fast {
        ($ctx:expr) => {{
            let ctx: usize = $ctx;
            decode_row_fast!(ctx << CTX_PB) as u8
        }};
    }

    macro_rules! decode_ctx_safe {
        ($ctx:expr) => {{
            let ctx: usize = $ctx;
            decode_row_safe!(ctx << CTX_PB) as u8
        }};
    }

    // Repeat offset `$ot` (0..=3, from `TOK_LUT`) moved to the front of the history, as
    // selects rather than a four-way jump, which mispredicts on most tokens.
    macro_rules! rep_offset {
        ($ot:expr, $off:ident) => {{
            let ot: u32 = $ot;
            if ot == 0 {
                $off = r0;
            } else if ot == 1 {
                $off = r1;
                r1 = r0;
                r0 = $off;
            } else if ot == 2 {
                $off = r2;
                r2 = r1;
                r1 = r0;
                r0 = $off;
            } else {
                $off = r3;
                r3 = r2;
                r2 = r1;
                r1 = r0;
                r0 = $off;
            }
        }};
    }

    macro_rules! emit_lits {
        ($ll:expr) => {{
            let mut ll: usize = $ll as usize;
            if (blk_end_p as usize) - (op as usize) < ll {
                return dec_err("literal overrun");
            }
            // A prefix decode holds only the literals up to `stop_p`: a run that reaches it is
            // cut there and decoding stops.
            if LIT_MODE <= 1 && (lp_end as usize) - (lp as usize) < ll {
                let avail = (lp_end as usize) - (lp as usize);
                if prefix_stop && op < stop_p && (stop_p as usize) - (op as usize) <= avail {
                    ll = avail;
                    stopped = true;
                } else {
                    return dec_err("literal overrun");
                }
            }
            if LIT_MODE == 0 {
                if track_b1 && ll > 0 {
                    last_b = *lp.add(ll - 1);
                }
                if ll <= 16 && (blk_end_p as usize) - (op as usize) >= 16 {
                    core::ptr::copy_nonoverlapping(lp, op, 16);
                } else if (blk_end_p as usize) - (op as usize) >= ll + 32 {
                    wildcopy32(op, lp, ll);
                } else if (blk_end_p as usize) - (op as usize) >= ll + 16 {
                    wildcopy16(op, lp, ll);
                } else {
                    core::ptr::copy_nonoverlapping(lp, op, ll);
                }
                lp = lp.add(ll);
                op = op.add(ll);
            } else if LIT_MODE == 1 {
                let r0_u = r0 as usize;
                let mut lb = last_b;
                if (op as usize) - (dst as usize) >= r0_u {
                    let refp = op.sub(r0_u);
                    for k in 0..ll {
                        lb = (*lp.add(k)).wrapping_add(*refp.add(k));
                        *op.add(k) = lb;
                    }
                } else {
                    for k in 0..ll {
                        let ref_b = if (op.add(k) as usize) - (dst as usize) >= r0_u {
                            *op.add(k).sub(r0_u)
                        } else {
                            0
                        };
                        lb = (*lp.add(k)).wrapping_add(ref_b);
                        *op.add(k) = lb;
                    }
                }
                if track_b1 {
                    last_b = lb;
                }
                lp = lp.add(ll);
                op = op.add(ll);
            } else if LIT_MODE == 2 {
                let mut prev = last_b;
                if (csend as usize) - (csp as usize) >= ll * 2 {
                    for _ in 0..ll {
                        let c = decode_ctx_fast!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                        *op = c;
                        op = op.add(1);
                        prev = c;
                    }
                } else {
                    for _ in 0..ll {
                        let c = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                        *op = c;
                        op = op.add(1);
                        prev = c;
                    }
                }
                last_b = prev;
            } else if LIT_MODE == 3 {
                let mut prev = last_b;
                let r0_u = r0 as usize;
                if (op as usize) - (dst as usize) >= r0_u && (csend as usize) - (csp as usize) >= ll * 2 {
                    for _ in 0..ll {
                        let d = decode_ctx_fast!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                        let c = d.wrapping_add(*op.sub(r0_u));
                        *op = c;
                        op = op.add(1);
                        prev = c;
                    }
                } else {
                    for _ in 0..ll {
                        let d = decode_ctx_safe!(*prev_to_ctx.get_unchecked(prev as usize) as usize);
                        let ref_b = if (op as usize) - (dst as usize) >= r0_u {
                            *op.sub(r0_u)
                        } else {
                            0
                        };
                        let c = d.wrapping_add(ref_b);
                        *op = c;
                        op = op.add(1);
                        prev = c;
                    }
                }
                last_b = prev;
            } else if LIT_MODE == 4 {
                let mut prev = last_b;
                let mut pos_rel = (op as usize) - (dst as usize);
                let r0_u = r0 as usize;
                if pos_rel >= r0_u && (csend as usize) - (csp as usize) >= ll * 2 {
                    for _ in 0..ll {
                        let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                            | ((prev as usize) >> pos_sub_prev_sh);
                        let d = decode_ctx_fast!(ctx);
                        let c = d.wrapping_add(*op.sub(r0_u));
                        *op = c;
                        op = op.add(1);
                        pos_rel += 1;
                        prev = c;
                    }
                } else {
                    for _ in 0..ll {
                        let ctx = ((pos_rel & pos_sub_mask) << pos_sub_sh)
                            | ((prev as usize) >> pos_sub_prev_sh);
                        let d = decode_ctx_safe!(ctx);
                        let ref_b = if pos_rel >= r0_u { *op.sub(r0_u) } else { 0 };
                        let c = d.wrapping_add(ref_b);
                        *op = c;
                        op = op.add(1);
                        pos_rel += 1;
                        prev = c;
                    }
                }
                last_b = prev;
            } else if LIT_MODE == 5 {
                // Positional order-1 raw.
                let mut prev = last_b;
                let mut pos_rel = (op as usize) - (dst as usize);
                if (csend as usize) - (csp as usize) >= ll * 2 {
                    for _ in 0..ll {
                        let ctx = ((pos_rel & 3) << 3) | ((prev as usize) >> 5);
                        let c = decode_ctx_fast!(ctx);
                        *op = c;
                        op = op.add(1);
                        pos_rel += 1;
                        prev = c;
                    }
                } else {
                    for _ in 0..ll {
                        let ctx = ((pos_rel & 3) << 3) | ((prev as usize) >> 5);
                        let c = decode_ctx_safe!(ctx);
                        *op = c;
                        op = op.add(1);
                        pos_rel += 1;
                        prev = c;
                    }
                }
                last_b = prev;
            } else if LIT_MODE == 6 {
                // LIT_MODE == 6: the class of the previous byte. `e` is the last table entry,
                // or the previous byte itself at the start of the run.
                let mut e = u32::from(last_b);
                if (csend as usize) - (csp as usize) >= ll * 2 {
                    for _ in 0..ll {
                        e = decode_row_fast!(((e << class_up) & class_rows) as usize);
                        *op = e as u8;
                        op = op.add(1);
                    }
                } else {
                    for _ in 0..ll {
                        e = decode_row_safe!(((e << class_up) & class_rows) as usize);
                        *op = e as u8;
                        op = op.add(1);
                    }
                }
                last_b = e as u8;
            } else {
                // LIT_MODE == 7 (internal loop_mode): Order-2 `(PREV2_CLS4[prev2], prev1)` KL clusters.
                // Hoist `PREV2_CLS4[prev1]` ahead of `decode_ctx_fast!` so the table load executes
                // in parallel with `o2_to_ctx` + `cluts` instead of extending the serial chain.
                let mut prev1 = last_b;
                let mut prev2 = last_b2;
                let mut p2_hi = (*PREV2_CLS4.get_unchecked(prev2 as usize) as usize) << 8;
                if (csend as usize) - (csp as usize) >= ll * 2 {
                    for _ in 0..ll {
                        let st = p2_hi | (prev1 as usize);
                        let next_p2_hi = (*PREV2_CLS4.get_unchecked(prev1 as usize) as usize) << 8;
                        let c = decode_ctx_fast!(*o2_to_ctx.get_unchecked(st) as usize);
                        *op = c;
                        op = op.add(1);
                        p2_hi = next_p2_hi;
                        prev2 = prev1;
                        prev1 = c;
                    }
                } else {
                    for _ in 0..ll {
                        let st = p2_hi | (prev1 as usize);
                        let next_p2_hi = (*PREV2_CLS4.get_unchecked(prev1 as usize) as usize) << 8;
                        let c = decode_ctx_safe!(*o2_to_ctx.get_unchecked(st) as usize);
                        *op = c;
                        op = op.add(1);
                        p2_hi = next_p2_hi;
                        prev2 = prev1;
                        prev1 = c;
                    }
                }
                last_b = prev1;
                last_b2 = prev2;
            }
        }};
    }

    // SAFETY: relies on the function's `# Safety` contract plus the in-loop checks:
    // - Batch loops require >= 32 tokens, >= 304 extra-bit bytes (32 tokens x <= 9 bytes plus
    //   an 8-byte load) and >= 1088 (mode 0) / 64 (ctx modes) bytes of output slack; a batch
    //   consumes <= 32 entries per side stream, covered by the 32-byte zero padding, or 34 bytes
    //   for the offset slots, which the context loop reads up to two ahead (padding symbols are
    //   0, valid table indices), and <= 528 literal bytes in mode 0 (16-byte
    //   over-copies), covered by the 528-byte literal padding. When `TOK_MODE != 0`, each active
    //   `tok_slices[c]` is likewise padded with 32 zero bytes, keeping any 32-token batch in
    //   bounds. Stream overruns are detected by the end-pointer checks after each batch.
    // - `seq_batch::advance` starts at the beginning of the block, with every position at or
    //   before its end, and leaves them so.
    // - Every match/short-rep checks `1 <= off <= op - dst` and `ml <= blk_end_p - op` (or
    //   the batch slack) before copying; over-copies stay within the slack checks.
    // - Table lookups use decoded symbols below their alphabets (TOK_LUT: 244 tokens < 256
    //   entries, LEN_TABLES: < 48, OFF_TABLES: < 64), and ctx-LUT rows are `< nctx`.
    // - The tail loop checks every stream/output bound individually.
    unsafe {
        let mut bit_pos: u32 = 0;

        // Zero-spill 32-token batch fast loop:
        // - For LIT_MODE == 0: outer check ensures >= 32 tokens, >= 1088B output slack
        //   (32 * (16+16) + 64B write slack), >= 304B extra_bits (32*9 + 16B load slack).
        // - Scratch Vecs (`extra_ll`, `extra_ml`, `off_slots[0..4]`, `align4`) are zero-padded
        //   by 32B and `lits` by 528B, so normal tokens (ll<=16, ml<=16, off>=16) execute with
        //   ZERO stream-end checks, ZERO output-bounds checks, and ZERO out-of-line calls!
        if LIT_MODE == 0 {
            #[cfg(target_arch = "x86_64")]
            if TOK_MODE == 0 && HAS_ALIGN4 == 0 && !prefix_stop && seqs_rem >= seq_batch::BATCH {
                let lim = seq_batch::Limits {
                    dst, blk_end: blk_end_p, lp_end, ell_end, eml_end, osp_end, br_end,
                };
                r0 = seq_batch::advance(
                    &lim, &mut seqs_rem, &mut tp, &mut lp, &mut ell_p, &mut eml_p, &mut osp,
                    &mut br_p, &mut bit_pos, &mut op, r0, &mut r1, &mut r2, &mut r3,
                );
            }
            'batch: while !prefix_stop && seqs_rem >= 32
                && (blk_end_p as usize) - (op as usize) >= 1088
                && (br_end as usize) - (br_p as usize) >= 304
            {
                let mut done = 0usize;
                while done < 32 {
                    let mut br_acc = load_u64_le(br_p) >> bit_pos;
                    let (tok, tok_c) = if TOK_MODE == 1 {
                        let p4 = ((op as usize) - (dst as usize)) & 3;
                        let t = *tp8[p4];
                        tp8[p4] = tp8[p4].add(1);
                        (t, p4)
                    } else if TOK_MODE == 2 {
                        let tc = *tok_prev_map.get_unchecked(last_b as usize) as usize;
                        let p = tp8.get_unchecked_mut(tc);
                        let t = **p;
                        *p = p.add(1);
                        (t, tc)
                    } else {
                        let t = *tp;
                        tp = tp.add(1);
                        (t, 0)
                    };
                    let te = *TOK_LUT.get_unchecked(tok as usize);
                    let llc = te & 3;
                    if llc < 3 {
                        core::ptr::copy_nonoverlapping(lp, op, 4);
                        if track_b1 && llc != 0 {
                            last_b = *lp.add(llc as usize - 1);
                        }
                        lp = lp.add(llc as usize);
                        op = op.add(llc as usize);
                    } else {
                        let saved_bp = bit_pos;
                        let ls = *ell_p as usize;
                        ell_p = ell_p.add(1);
                        let eb = *LEN_TABLES.ebits.get_unchecked(ls) as u32;
                        let ev = bzhi_u64(br_acc, eb) as u32;
                        br_acc >>= eb;
                        bit_pos += eb;
                        let ll = (3 + *LEN_TABLES.base.get_unchecked(ls) + ev) as usize;
                        core::ptr::copy_nonoverlapping(lp, op, 16);
                        if ll > 16 {
                            if lp > lp_end || (lp_end as usize) - (lp as usize) < ll {
                                return dec_err("literal overrun");
                            }
                            if (blk_end_p as usize) - (op as usize) < ll + 1088 {
                                if TOK_MODE != 0 {
                                    tp8[tok_c] = tp8[tok_c].sub(1);
                                } else {
                                    tp = tp.sub(1);
                                }
                                ell_p = ell_p.sub(1);
                                bit_pos = saved_bp;
                                seqs_rem -= done;
                                break 'batch;
                            }
                            wildcopy32(op.add(16), lp.add(16), ll - 16);
                        }
                        if track_b1 {
                            last_b = *lp.add(ll - 1);
                        }
                        lp = lp.add(ll);
                        op = op.add(ll);
                    }
                    done += 1;

                    if (te & (1u32 << 9)) != 0 {
                        br_p = br_p.add((bit_pos >> 3) as usize);
                        bit_pos &= 7;
                        if r0 == 0 || (op as usize) - (dst as usize) < r0 as usize {
                            return dec_err("short-rep out of bounds");
                        }
                        let b = *op.sub(r0 as usize);
                        *op = b;
                        op = op.add(1);
                        if track_b1 {
                            last_b = b;
                        }
                        continue;
                    }

                    let otype = (te >> 6) & 7;
                    let mlc = (te >> 2) & 15;
                    let mut ml = mlc + 2;
                    if mlc == 11 {
                        let ms = *eml_p as usize;
                        eml_p = eml_p.add(1);
                        let eb = *LEN_TABLES.ebits.get_unchecked(ms) as u32;
                        let ev = bzhi_u64(br_acc, eb) as u32;
                        br_acc >>= eb;
                        bit_pos += eb;
                        ml = 13 + *LEN_TABLES.base.get_unchecked(ms) + ev;
                    }

                    let off: u32;
                    if otype == 4 {
                        let ls = (te >> 16) as usize;
                        let slot = *osp[ls] as usize;
                        osp[ls] = osp[ls].add(1);
                        if bit_pos >= 32 {
                            br_p = br_p.add((bit_pos >> 3) as usize);
                            bit_pos &= 7;
                            br_acc = load_u64_le(br_p) >> bit_pos;
                        }
                        let oe = *OFF_TABLES.get_unchecked(slot);
                        let eb = oe.ebits;
                        let ev = if use_align4 {
                            if eb >= 4 {
                                let a4 = *a4p as u32;
                                a4p = a4p.add(1);
                                let hi_eb = eb - 4;
                                let hi = (bzhi_u64(br_acc, hi_eb) as u32) << 4;
                                bit_pos += hi_eb;
                                hi | a4
                            } else {
                                let v = bzhi_u64(br_acc, eb) as u32;
                                bit_pos += eb;
                                v
                            }
                        } else {
                            let v = bzhi_u64(br_acc, eb) as u32;
                            bit_pos += eb;
                            v
                        };
                        let off64 = oe.base as u64 + ev as u64;
                        if off64 > ((op as usize) - (dst as usize)) as u64
                            || off64 > u32::MAX as u64
                        {
                            return dec_err("match out of bounds");
                        }
                        off = off64 as u32;
                        r3 = r2;
                        r2 = r1;
                        r1 = r0;
                        r0 = off;
                    } else {
                        rep_offset!(otype, off);
                        if off == 0 || (op as usize) - (dst as usize) < off as usize {
                            return dec_err("match out of bounds");
                        }
                    }

                    br_p = br_p.add((bit_pos >> 3) as usize);
                    bit_pos &= 7;

                    let ml_u = ml as usize;
                    if off >= 16 {
                        let src = op.sub(off as usize);
                        core::ptr::copy_nonoverlapping(src, op, 16);
                        if ml_u > 16 {
                            let avail = (blk_end_p as usize) - (op as usize);
                            if avail < ml_u {
                                return dec_err("match out of bounds");
                            }
                            if off >= 32 && avail >= ml_u + 32 {
                                wildcopy32(op.add(16), src.add(16), ml_u - 16);
                            } else if avail >= ml_u + 16 {
                                wildcopy16(op.add(16), src.add(16), ml_u - 16);
                            } else if ml_u - 16 <= off as usize {
                                core::ptr::copy_nonoverlapping(src.add(16), op.add(16), ml_u - 16);
                            } else {
                                for i in 16..ml_u {
                                    *op.add(i) = *src.add(i);
                                }
                            }
                            op = op.add(ml_u);
                            if track_b1 {
                                last_b = if (off as usize) >= ml_u {
                                    *src.add(ml_u - 1)
                                } else {
                                    *op.sub(1)
                                };
                            }
                            if (blk_end_p as usize) - (op as usize) < 1088 {
                                break;
                            }
                        } else {
                            if track_b1 {
                                last_b = *src.add(ml_u - 1);
                            }
                            op = op.add(ml_u);
                        }
                    } else {
                        if (blk_end_p as usize) - (op as usize) < ml_u {
                            return dec_err("match out of bounds");
                        }
                        copy_match(op, off as usize, ml_u, blk_end_p, dst);
                        op = op.add(ml_u);
                        if track_b1 {
                            last_b = *op.sub(1);
                        }
                        if (blk_end_p as usize) - (op as usize) < 1088 {
                            break;
                        }
                    }
                }
                seqs_rem -= done;

                // Verify stream end pointers ONCE per 32-token batch.
                if ell_p > ell_end
                    || eml_p > eml_end
                    || osp[0] > osp_end[0]
                    || osp[1] > osp_end[1]
                    || osp[2] > osp_end[2]
                    || osp[3] > osp_end[3]
                    || (use_align4 && a4p > a4p_end)
                    || (TOK_MODE == 1
                        && (tp8[0] > tp8_end[0]
                            || tp8[1] > tp8_end[1]
                            || tp8[2] > tp8_end[2]
                            || tp8[3] > tp8_end[3]))
                    || (TOK_MODE == 2
                        && (tp8[0] > tp8_end[0]
                            || tp8[1] > tp8_end[1]
                            || tp8[2] > tp8_end[2]
                            || tp8[3] > tp8_end[3]
                            || tp8[4] > tp8_end[4]
                            || tp8[5] > tp8_end[5]
                            || tp8[6] > tp8_end[6]
                            || tp8[7] > tp8_end[7]))
                    || lp > lp_end
                {
                    return dec_err("stream underrun");
                }
            }
            if ell_p > ell_end
                || eml_p > eml_end
                || osp[0] > osp_end[0]
                || osp[1] > osp_end[1]
                || osp[2] > osp_end[2]
                || osp[3] > osp_end[3]
                || (use_align4 && a4p > a4p_end)
                || (TOK_MODE == 1
                    && (tp8[0] > tp8_end[0]
                        || tp8[1] > tp8_end[1]
                        || tp8[2] > tp8_end[2]
                        || tp8[3] > tp8_end[3]))
                || (TOK_MODE == 2
                    && (tp8[0] > tp8_end[0]
                        || tp8[1] > tp8_end[1]
                        || tp8[2] > tp8_end[2]
                        || tp8[3] > tp8_end[3]
                        || tp8[4] > tp8_end[4]
                        || tp8[5] > tp8_end[5]
                        || tp8[6] > tp8_end[6]
                        || tp8[7] > tp8_end[7]))
                || lp > lp_end
            {
                return dec_err("stream underrun");
            }
        } else {
            // Fast 32-token batched loop for context-modelled literal modes (LIT_MODE 1..=7,
            // covering both standard pb=10 and high-precision pb=11/12).
            //
            // Keep each context's next token-table entry ready. Once the output position
            // or previous byte gives the context, the stream pointer, token and table entry
            // for the refill are off the dependency chain to the next sequence. The refill
            // reads one past the last token, at most 33 bytes past the count in one batch:
            // `tok_slices` carry 33 bytes past each count, of which the first 32 are zero.
            let mut te8 = [0u32; 8];
            if TOK_MODE != 0 {
                for c in 0..8 {
                    if !tok_slices[c].is_empty() {
                        te8[c] = *TOK_LUT.get_unchecked(*tp8[c] as usize);
                    }
                }
            }
            // `next_off[ls]`: the table entry of the next slot of offset stream `ls`, kept ahead for
            // the same reason. A batch takes at most 32 slots of a stream, and the two slots after
            // them are read too, here and for the guesses below: `off_slots` carry 34 zero bytes
            // past each count.
            let mut next_off = [OffEntry { base: 0, ebits: 0 }; 4];
            if seqs_rem > 0 {
                next_off = osp.map(|p| *OFF_TABLES.get_unchecked(*p as usize));
            }
            // The source of a far match is often in no cache, and with `tok_prev` or context
            // literals all that follows waits for its last bytes. Its offset can be guessed
            // while the match before it is copied: a new offset of the last stream (length 5 or
            // more), after lengths without extra bits. Worth it where most tokens are like that.
            let guess_next = 5 * n_offs[3] >= 3 * n_seqs;
            macro_rules! next_token {
                () => {{
                    // Position mode has four active streams. In previous-byte mode the
                    // fixed and unpacked maps give indices below the active count.
                    let tc = if TOK_MODE == 1 {
                        ((op as usize) - (dst as usize)) & 3
                    } else {
                        *tok_prev_map.get_unchecked(last_b as usize) as usize
                    };
                    let te = *te8.get_unchecked(tc);
                    let np = tp8.get_unchecked(tc).add(1);
                    *tp8.get_unchecked_mut(tc) = np;
                    *te8.get_unchecked_mut(tc) = *TOK_LUT.get_unchecked(*np as usize);
                    te
                }};
            }
            while !prefix_stop && seqs_rem >= 32
                && (blk_end_p as usize) - (op as usize) >= 64
                && (br_end as usize) - (br_p as usize) >= 304
            {
                let mut done = 0usize;
                while done < 32 {
                    let mut br_acc = load_u64_le(br_p) >> bit_pos;
                    let te = if TOK_MODE != 0 {
                        next_token!()
                    } else {
                        let t = *tp;
                        tp = tp.add(1);
                        *TOK_LUT.get_unchecked(t as usize)
                    };
                    done += 1;
                    let llc = te & 3;
                    let mut ll = llc;
                    if llc == 3 {
                        let ls = *ell_p as usize;
                        ell_p = ell_p.add(1);
                        let eb = *LEN_TABLES.ebits.get_unchecked(ls) as u32;
                        let ev = bzhi_u64(br_acc, eb) as u32;
                        br_acc >>= eb;
                        bit_pos += eb;
                        ll = 3 + *LEN_TABLES.base.get_unchecked(ls) + ev;
                    }

                    // A short repeat is a repeat of `r0` of one byte. New offsets, repeats and the
                    // history take selects: which one a token has is close to random, and a
                    // branch on it mispredicts on a large share of the tokens.
                    let otype = (te >> 6) & 7;
                    let mut ml_u = ((te >> 10) & 15) as usize;
                    if ml_u == 13 {
                        let ms = *eml_p as usize;
                        eml_p = eml_p.add(1);
                        let eb = *LEN_TABLES.ebits.get_unchecked(ms) as u32;
                        let ev = bzhi_u64(br_acc, eb) as u32;
                        br_acc >>= eb;
                        bit_pos += eb;
                        ml_u = (13 + *LEN_TABLES.base.get_unchecked(ms) + ev) as usize;
                    }
                    if bit_pos >= 32 {
                        br_p = br_p.add((bit_pos >> 3) as usize);
                        bit_pos &= 7;
                        br_acc = load_u64_le(br_p) >> bit_pos;
                    }

                    // Bit 8 is the high bit of otype (0..=4). Use it directly so that
                    // masking the extra bits does not introduce a branch on repeat vs new.
                    let is_new = (te >> 8) & 1;
                    let ls = (te >> 16) as usize;
                    let oe = *next_off.get_unchecked(ls);
                    let slot_p = osp.get_unchecked(ls).add(is_new as usize);
                    *osp.get_unchecked_mut(ls) = slot_p;
                    *next_off.get_unchecked_mut(ls) = *OFF_TABLES.get_unchecked(*slot_p as usize);
                    // No extra bits for a repeat.
                    let eb = oe.ebits & is_new.wrapping_neg();
                    let ev = if use_align4 {
                        let low = u32::from(eb >= 4);
                        let a4 = u32::from(*a4p) & low.wrapping_neg();
                        a4p = a4p.add(low as usize);
                        let hi_eb = eb - 4 * low;
                        bit_pos += hi_eb;
                        ((bzhi_u64(br_acc, hi_eb) as u32) << (4 * low)) | a4
                    } else {
                        bit_pos += eb;
                        bzhi_u64(br_acc, eb) as u32
                    };
                    br_p = br_p.add((bit_pos >> 3) as usize);
                    bit_pos &= 7;

                    let older = select_unpredictable(otype == 2, r2, r3);
                    let repeat = select_unpredictable(otype == 0, r0, r1);
                    let repeat = select_unpredictable(otype >= 2, older, repeat);
                    // `1 << 32`, the end of slot 63, wraps to 0: refused below as 0 is.
                    let off = select_unpredictable(is_new != 0, oe.base.wrapping_add(ev), repeat);
                    // Start fetching the source before the dependent literal lookups. The hint
                    // never dereferences this address. Validate the match after emitting
                    // the literals, which still need the old repeat history.
                    prefetch_t0(op.wrapping_add(ll as usize).wrapping_sub(off as usize));
                    if ll != 0 {
                        emit_lits!(ll);
                    }
                    r3 = select_unpredictable(otype >= 3, r2, r3);
                    r2 = select_unpredictable(otype >= 2, r1, r2);
                    r1 = select_unpredictable(otype >= 1, r0, r1);
                    r0 = off;

                    let avail = (blk_end_p as usize) - (op as usize);
                    if (off as usize).wrapping_sub(1) >= (op as usize) - (dst as usize)
                        || avail < ml_u
                    {
                        return dec_err("match out of bounds");
                    }
                    let src = op.sub(off as usize);
                    let before = last_b;
                    if off >= 16 && ml_u <= 32 && avail >= 32 {
                        core::ptr::copy_nonoverlapping(src, op, 16);
                        core::ptr::copy_nonoverlapping(src.add(16), op.add(16), 16);
                        // From the source, even where the match overlaps itself: its last bytes
                        // are then in the first half, written above.
                        if track_b1 {
                            last_b = *src.add(ml_u - 1);
                        }
                        if track_b2 {
                            let two = usize::from(ml_u >= 2);
                            last_b2 = select_unpredictable(ml_u >= 2, *src.add(ml_u - 1 - two), before);
                        }
                        op = op.add(ml_u);
                    } else if ml_u == 1 {
                        last_b = *src;
                        *op = last_b;
                        last_b2 = before;
                        op = op.add(1);
                    } else {
                        let ahead = off as usize >= ml_u;
                        if track_b1 && ahead {
                            last_b = *src.add(ml_u - 1);
                            last_b2 = *src.add(ml_u - 2);
                        }
                        copy_match(op, off as usize, ml_u, blk_end_p, dst);
                        op = op.add(ml_u);
                        if track_b1 && !ahead {
                            last_b = *op.sub(1);
                            last_b2 = *op.sub(2);
                        }
                    }
                    if guess_next {
                        let low = if use_align4 { next_off[3].ebits.min(4) } else { 0 };
                        let acc = load_u64_le(br_p) >> bit_pos;
                        let guess = |acc: u64, oe: OffEntry| {
                            let bits = bzhi_u64(acc, oe.ebits - oe.ebits.min(low)) as u32;
                            oe.base.wrapping_add(bits << low) as usize
                        };
                        prefetch_t0(op.wrapping_sub(guess(acc, next_off[3])));
                        // And the one after it, some 8 bytes further.
                        let after = *OFF_TABLES.get_unchecked(*osp[3].add(1) as usize);
                        let acc = acc >> (next_off[3].ebits - low);
                        prefetch_t0(op.wrapping_add(8).wrapping_sub(guess(acc, after)));
                    }
                    if (blk_end_p as usize) - (op as usize) < 64 {
                        break;
                    }
                }
                seqs_rem -= done;

                if ell_p > ell_end
                    || eml_p > eml_end
                    || osp[0] > osp_end[0]
                    || osp[1] > osp_end[1]
                    || osp[2] > osp_end[2]
                    || osp[3] > osp_end[3]
                    || (use_align4 && a4p > a4p_end)
                    || (TOK_MODE == 1
                        && (tp8[0] > tp8_end[0]
                            || tp8[1] > tp8_end[1]
                            || tp8[2] > tp8_end[2]
                            || tp8[3] > tp8_end[3]))
                    || (TOK_MODE == 2
                        && (tp8[0] > tp8_end[0]
                            || tp8[1] > tp8_end[1]
                            || tp8[2] > tp8_end[2]
                            || tp8[3] > tp8_end[3]
                            || tp8[4] > tp8_end[4]
                            || tp8[5] > tp8_end[5]
                            || tp8[6] > tp8_end[6]
                            || tp8[7] > tp8_end[7]))
                {
                    return dec_err("stream underrun");
                }
            }
        }

        // Safe tail loop for the final tokens near `blk_end_p` or `br_end`.
        let mut br_acc: u64 = 0;
        let mut br_bits: u32 = 0;
        if seqs_rem > 0 {
            while br_bits <= 56 && br_p < br_end {
                br_acc |= (*br_p as u64) << br_bits;
                br_p = br_p.add(1);
                br_bits += 8;
            }
            if bit_pos > 0 {
                if br_bits >= bit_pos {
                    br_acc >>= bit_pos;
                    br_bits -= bit_pos;
                } else {
                    br_acc = 0;
                    br_bits = 0;
                }
            }
        }

        macro_rules! br_get {
            ($n:expr) => {{
                let n: u32 = $n;
                if n == 0 {
                    0u32
                } else {
                    if br_bits < n {
                        while br_bits <= 56 && br_p < br_end {
                            br_acc |= (*br_p as u64) << br_bits;
                            br_p = br_p.add(1);
                            br_bits += 8;
                        }
                    }
                    let v = bzhi_u64(br_acc, n) as u32;
                    br_acc >>= n;
                    br_bits = br_bits.saturating_sub(n);
                    v
                }
            }};
        }

        while seqs_rem > 0 {
            if prefix_stop && op >= stop_p {
                stopped = true;
                break;
            }
            seqs_rem -= 1;
            let tok = if TOK_MODE == 1 {
                let p4 = ((op as usize) - (dst as usize)) & 3;
                if tp8[p4] >= tp8_end[p4] {
                    return dec_err("tok_pos4 stream underrun");
                }
                let t = *tp8[p4];
                tp8[p4] = tp8[p4].add(1);
                t
            } else if TOK_MODE == 2 {
                let tc = *tok_prev_map.get_unchecked(last_b as usize) as usize;
                if tp8[tc] >= tp8_end[tc] {
                    return dec_err("tok_prev stream underrun");
                }
                let t = *tp8[tc];
                tp8[tc] = tp8[tc].add(1);
                t
            } else {
                let t = *tp;
                tp = tp.add(1);
                t
            };
            let te = *TOK_LUT.get_unchecked(tok as usize);
            let llc = te & 3;
            let mut ll = llc;
            if llc == 3 {
                if ell_p >= ell_end {
                    return dec_err("corrupt extra ll");
                }
                let ls = *ell_p as usize;
                ell_p = ell_p.add(1);
                ll = 3 + *LEN_TABLES.base.get_unchecked(ls)
                    + br_get!(*LEN_TABLES.ebits.get_unchecked(ls) as u32);
            }

            if ll != 0 {
                emit_lits!(ll);
                if stopped {
                    break;
                }
            }

            if (te & (1u32 << 9)) != 0 {
                if r0 == 0 || (op as usize) - (dst as usize) < r0 as usize || op >= blk_end_p {
                    return dec_err("short-rep out of bounds");
                }
                let b = *op.sub(r0 as usize);
                *op = b;
                op = op.add(1);
                if track_b2 {
                    last_b2 = last_b;
                }
                if track_b1 {
                    last_b = b;
                }
                continue;
            }

            let otype = (te >> 6) & 7;
            let mlc = (te >> 2) & 15;
            let mut ml = mlc + 2;
            if mlc == 11 {
                if eml_p >= eml_end {
                    return dec_err("corrupt extra ml");
                }
                let ms = *eml_p as usize;
                eml_p = eml_p.add(1);
                ml = 13 + *LEN_TABLES.base.get_unchecked(ms)
                    + br_get!(*LEN_TABLES.ebits.get_unchecked(ms) as u32);
            }

            let off: u32;
            if otype == 4 {
                let ls = (te >> 16) as usize;
                if osp[ls] >= osp_end[ls] {
                    return dec_err("offset slot underrun");
                }
                let slot = *osp[ls] as usize;
                osp[ls] = osp[ls].add(1);
                let oe = *OFF_TABLES.get_unchecked(slot);
                let eb = oe.ebits;
                let ev = if use_align4 {
                    if eb >= 4 {
                        if a4p >= a4p_end {
                            return dec_err("align4 underrun");
                        }
                        let a4 = *a4p as u32;
                        a4p = a4p.add(1);
                        let hi = if eb > 4 { br_get!(eb - 4) << 4 } else { 0 };
                        hi | a4
                    } else {
                        br_get!(eb)
                    }
                } else {
                    br_get!(eb)
                };
                let off64 = oe.base as u64 + ev as u64;
                if off64 > ((op as usize) - (dst as usize)) as u64 || off64 > u32::MAX as u64 {
                    return dec_err("match out of bounds");
                }
                off = off64 as u32;
                r3 = r2;
                r2 = r1;
                r1 = r0;
                r0 = off;
            } else if otype == 0 {
                off = r0;
            } else if otype == 1 {
                off = r1;
                r1 = r0;
                r0 = off;
            } else if otype == 2 {
                off = r2;
                r2 = r1;
                r1 = r0;
                r0 = off;
            } else {
                off = r3;
                r3 = r2;
                r2 = r1;
                r1 = r0;
                r0 = off;
            }

            if off == 0
                || (op as usize) - (dst as usize) < off as usize
                || (blk_end_p as usize) - (op as usize) < ml as usize
            {
                return dec_err("match out of bounds");
            }
            copy_match(op, off as usize, ml as usize, blk_end_p, dst);
            op = op.add(ml as usize);
            if track_b2 {
                let w = load_u16_le(op.sub(2));
                last_b2 = w as u8;
                last_b = (w >> 8) as u8;
            } else if track_b1 {
                last_b = *op.sub(1);
            }
        }

        if prefix_stop && op >= stop_p {
            stopped = true;
        }
        if last_ll != 0 && !stopped {
            emit_lits!(last_ll);
        }
    }

    if stopped {
        // Prefix decode: `stop_p` is reached; the rest of the block is not decoded.
        *out_p = op;
        return Ok(());
    }
    if op != blk_end_p {
        return dec_err("block end mismatch");
    }
    if LIT_MODE <= 1 {
        if lp != lp_end {
            return dec_err("literal count mismatch");
        }
    } else if csp != csend {
        return dec_err("ctx literal stream mismatch");
    }
    if TOK_MODE != 0 && tp8 != tp8_end {
        return dec_err("token count mismatch");
    }
    *out_p = op;
    rep[0] = r0;
    rep[1] = r1;
    rep[2] = r2;
    rep[3] = r3;
    Ok(())
}

/// Test-only per-block decode timings (see the ignored `prof_decode_file` test).
#[cfg(test)]
mod dec_prof {
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug)]
    pub(super) struct Rec {
        /// `(loop_mode, prob_bits, tok_mode, has_align4, literal_only)`.
        pub key: (u8, u8, u8, bool, bool),
        pub blk_len: usize,
        pub n_lits: usize,
        pub n_seqs: usize,
        pub streams_ns: u64,
        pub loop_ns: u64,
    }

    thread_local! {
        pub(super) static RECS: RefCell<Option<Vec<Rec>>> = const { RefCell::new(None) };
    }

    pub(super) fn push(r: Rec) {
        RECS.with(|v| {
            if let Some(v) = v.borrow_mut().as_mut() {
                v.push(r);
            }
        });
    }
}

struct DecompressScratch {
    lits: Vec<u8>,
    tokens: Vec<u8>,
    off_slots: [Vec<u8>; 4],
    align4: Vec<u8>,
    extra_ll: Vec<u8>,
    extra_ml: Vec<u8>,
    rtab12: RansDecTable<12>,
    rtab11: RansDecTable<11>,
    rtab10: RansDecTable<10>,
    ctx_dec: Rans2CtxDecoder<10>,
    prev_to_ctx: [u8; 256],
    o2_to_ctx: [u8; 1024],
    tok_prev_map: [u8; 256],
    table_hist: Box<TableHistory>,
    ctx_lut_synced: [bool; 64],
    ctx_lut_pb: u8,
    /// Tables of the fast blocks, from the first one on.
    fast: Option<Box<fast_block::Decoder>>,
    /// Bytes the stream buffers above may still grow by.
    room: usize,
}

impl DecompressScratch {
    fn new() -> Self {
        Self::with_room(usize::MAX)
    }

    /// A scratch whose stream buffers stay within `room` bytes in total.
    fn with_room(room: usize) -> Self {
        Self {
            room,
            lits: Vec::new(),
            tokens: Vec::new(),
            off_slots: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            align4: Vec::new(),
            extra_ll: Vec::new(),
            extra_ml: Vec::new(),
            rtab12: RansDecTable::<12>::new(),
            rtab11: RansDecTable::<11>::new(),
            rtab10: RansDecTable::<10>::new(),
            ctx_dec: Rans2CtxDecoder::<10>::new(),
            prev_to_ctx: [0u8; 256],
            o2_to_ctx: [0u8; 1024],
            tok_prev_map: [0u8; 256],
            table_hist: TableHistory::new(),
            ctx_lut_synced: [false; 64],
            ctx_lut_pb: 0,
            fast: None,
        }
    }

    /// Bytes currently retained (by capacity) across the stream buffers.
    fn held_bytes(&self) -> usize {
        self.lits.capacity()
            + self.tokens.capacity()
            + self.off_slots.iter().map(Vec::capacity).sum::<usize>()
            + self.align4.capacity()
            + self.extra_ll.capacity()
            + self.extra_ml.capacity()
    }

    /// Re-bases `room` for a new chunk while keeping faulted-in stream buffers and the
    /// fast-block decoder when retained capacities fit within `max_room`.
    fn reset_room(&mut self, max_room: usize) {
        let held = self.held_bytes();
        if held > max_room {
            self.lits = Vec::new();
            self.tokens = Vec::new();
            self.off_slots = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            self.align4 = Vec::new();
            self.extra_ll = Vec::new();
            self.extra_ml = Vec::new();
            self.room = max_room;
        } else {
            self.room = max_room - held;
        }
    }
}

/// Reusable Turbo decoder scratch held per worker across segments.
pub struct ClDecodeScratch(DecompressScratch);

impl ClDecodeScratch {
    pub fn new() -> Self {
        Self(DecompressScratch::new())
    }
}

impl Default for ClDecodeScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable Turbo encoder tables and buffers, kept by one thread from segment to segment.
///
/// A used scratch codes the same bytes as a new one. Another level starts from new tables.
#[derive(Default)]
pub struct ClEncodeScratch {
    state: Option<(i32, WorkerEncState)>,
    bcj_tmp: Vec<u8>,
}

/// Grows a stream buffer to `needed` bytes and charges only capacity growth to `room`.
#[inline(always)]
fn ensure_len(buf: &mut Vec<u8>, needed: usize, room: &mut usize) -> Result<()> {
    if buf.len() < needed {
        let cap = buf.capacity();
        if needed > cap {
            let grow = needed - cap;
            if grow > *room {
                return Err(Error::InvalidInput("UL block exceeds the memory plan".into()));
            }
            buf.try_reserve_exact(needed - buf.len())
                .map_err(|_| Error::CorruptStream("UL scratch allocation failed".into()))?;
            *room = room.saturating_sub(buf.capacity().saturating_sub(cap));
        }
        buf.resize(needed, 0);
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn init_ctx_hp_stream(
    lit_mode: u8,
    pb: u8,
    nctx: usize,
    class_shift: u32,
    n_lits: usize,
    blk_slice: &[u8],
    bp: &mut usize,
    sc: &mut DecompressScratch,
) -> Result<()> {
    let hist = Some((
        &mut sc.table_hist.lit_ctx_pb,
        &mut sc.table_hist.lit_ctx,
        &mut sc.ctx_lut_synced,
    ));
    if lit_mode == 7 {
        ensure_len(&mut sc.lits, n_lits + 528, &mut sc.room)?;
        let ok = match pb {
            11 => rans4q_class_decode::<11>(
                blk_slice,
                bp,
                &mut sc.lits[..n_lits],
                n_lits,
                class_shift,
                &mut sc.ctx_dec.luts,
                hist,
            ),
            12 => rans4q_class_decode::<12>(
                blk_slice,
                bp,
                &mut sc.lits[..n_lits],
                n_lits,
                class_shift,
                &mut sc.ctx_dec.luts,
                hist,
            ),
            _ => unreachable!(),
        };
        if !ok {
            return dec_err("corrupt quartered literal stream");
        }
        sc.lits[n_lits..n_lits + 528].fill(0);
        return Ok(());
    }
    let ok = match pb {
        11 => sc.ctx_dec.init_with_hist_pb::<11>(blk_slice, bp, nctx, hist),
        12 => sc.ctx_dec.init_with_hist_pb::<12>(blk_slice, bp, nctx, hist),
        _ => unreachable!(),
    };
    if !ok {
        let err_msg = match lit_mode {
            2 | 3 => "corrupt ctx literal stream",
            6 => "corrupt class literal stream",
            _ => "corrupt pos ctx literal stream",
        };
        return dec_err(err_msg);
    }
    Ok(())
}

#[inline]
fn decompress_chunk(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    sc: &mut DecompressScratch,
) -> Result<()> {
    let n = dst.len();
    decompress_chunk_upto(src, dst, sc, n, n, None)
}

/// [`decompress_chunk`], which also returns the CRC-32 of `dst`. It takes that of each block right
/// behind the block, while its bytes are in the cache.
fn decompress_chunk_crc(src: &[u8], dst: &mut [MaybeUninit<u8>], sc: &mut DecompressScratch) -> Result<u32> {
    let n = dst.len();
    let mut crc = 0;
    decompress_chunk_upto(src, dst, sc, n, n, Some(&mut crc))?;
    Ok(crc)
}

/// Decodes a chunk of `full_len` bytes into `dst`, or only its start: with `stop < full_len`,
/// `dst` ends with the block that holds byte `stop - 1` (see [`scan_chunk`]), decoding stops
/// once `stop` bytes are out, and `dst[stop..]` may stay uninitialized. In the block that holds
/// `stop`, every stream is decoded only as far as `stop` can need it (a token, an offset, a
/// length or a literal makes at least one byte), and the block loop takes its checked path
/// and returns at `stop`. A fast block, 128 KiB at most, is decoded whole instead. The parts of
/// the chunk past `stop` that this leaves are not read, so they are not checked either, except
/// by the header walk of [`scan_chunk`].
///
/// Continues `crc`, if there is one, with the bytes of the chunk. A prefix has none.
fn decompress_chunk_upto(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    sc: &mut DecompressScratch,
    stop: usize,
    full_len: usize,
    mut crc: Option<&mut u32>,
) -> Result<()> {
    // A prefix decode. `dst` may then still end with the last block of the chunk.
    let truncated = stop < full_len;
    if stop > dst.len() || dst.len() > full_len || (truncated && stop == 0) {
        return Err(Error::InvalidInput("UL chunk prefix out of range".into()));
    }
    let mut p: usize = 0;
    let end = src.len();
    if p >= end {
        return dec_err("truncated chunk flags");
    }
    let chunk_flags = src[p];
    p += 1;

    let mut bcj_mask: &[u8] = &[];
    let mut bcj_nsegs: usize = 0;
    if (chunk_flags & 1) != 0 {
        if end - p < 4 {
            return dec_err("truncated bcj header");
        }
        bcj_nsegs = get_u32(&src[p..]) as usize;
        p += 4;
        let max_segs = full_len.div_ceil(BCJ_SEG_SIZE);
        if bcj_nsegs > max_segs {
            return dec_err("corrupt bcj segment count");
        }
        let mbytes = bcj_nsegs
            .checked_add(7)
            .ok_or_else(|| Error::CorruptStream("corrupt bcj segment count".into()))?
            >> 3;
        if end - p < mbytes {
            return dec_err("truncated bcj bitmap");
        }
        bcj_mask = &src[p..p + mbytes];
        p += mbytes;
    }

    let orig_len = dst.len();
    let dst_base = dst.as_mut_ptr() as *mut u8;
    let mut out_p = dst_base;
    // SAFETY: one-past-the-end pointer of `dst`.
    let out_end = unsafe { dst_base.add(orig_len) };

    let mut rep = [1u32, 4, 8, 16];
    sc.table_hist.clear();
    sc.ctx_lut_synced.fill(false);
    sc.ctx_lut_pb = 0;
    if let Some(fast) = &mut sc.fast {
        fast.forget();
    }

    // The filter comes behind all blocks, and the CRC-32 behind the filter.
    let mut block_crc = crc.take_if(|_| bcj_nsegs == 0);
    // Where the bytes begin that the CRC-32 does not have yet.
    let mut fresh = 0;
    let mut sum_up = |out_p: *mut u8| {
        if let Some(crc) = &mut block_crc {
            let from = core::mem::replace(&mut fresh, out_p as usize - dst_base as usize);
            // SAFETY: the blocks up to `out_p` are decoded, and no later one changes them. Nothing
            // else refers to `dst` during the call.
            **crc = crc32_update(**crc, unsafe { core::slice::from_raw_parts(dst_base.add(from), fresh - from) });
        }
    };

    while out_p < out_end {
        sum_up(out_p);
        if end - p < 5 {
            return dec_err("truncated block header");
        }
        let blk_len = get_u32(&src[p..]) as usize;
        let mode = src[p + 4];
        p += 5;
        if blk_len == 0 || (out_end as usize) - (out_p as usize) < blk_len {
            return dec_err("invalid block length");
        }
        if mode == 0 {
            if end - p < blk_len {
                return dec_err("truncated raw block");
            }
            // SAFETY: `p + blk_len <= end` (checked) and `out_p + blk_len <= out_end` (checked
            // above); `src` and `dst` are distinct allocations.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(p), out_p, blk_len);
                out_p = out_p.add(blk_len);
            }
            p += blk_len;
            continue;
        }
        if mode != 1 && mode != fast_block::MODE {
            return dec_err("unknown block mode");
        }
        if end - p < 4 {
            return dec_err("truncated compressed block size");
        }
        let csize = get_u32(&src[p..]) as usize;
        p += 4;
        if end - p < csize {
            return dec_err("truncated compressed block");
        }
        let blk_slice = &src[p..p + csize];
        p += csize;

        if mode == fast_block::MODE {
            let at = (out_p as usize) - (dst_base as usize);
            let fast = sc.fast.get_or_insert_with(fast_block::Decoder::new);
            // SAFETY: `dst` has `orig_len` bytes, the first `at` of which are decoded, and the
            // block fits in the rest (checked above).
            unsafe {
                fast.decode(
                    src, p - csize..p, dst_base, orig_len, at..at + blk_len, &mut rep, &mut sc.lits,
                    &mut sc.room,
                )?;
                out_p = out_p.add(blk_len);
            }
            if truncated && at + blk_len >= stop {
                break;
            }
            continue;
        }

        if blk_slice.is_empty() {
            return dec_err("truncated block subheader");
        }
        // How many symbols of each stream the output up to `stop` can need: `usize::MAX`
        // unless `stop` falls inside this block. Every token makes one byte at least, as does
        // every literal, offset, align4 symbol and extra length, so `stop - blk_start` bounds
        // each of them (see `decompress_chunk_upto`).
        let blk_start = (out_p as usize) - (dst_base as usize);
        let need = match stop.checked_sub(blk_start) {
            Some(d) if d < blk_len => d,
            _ => usize::MAX,
        };
        // SAFETY: `blk_start + need <= blk_start + blk_len`, inside `dst`, when `need` is set.
        let stop_p = if need == usize::MAX {
            unsafe { out_p.add(blk_len) }
        } else {
            unsafe { out_p.add(need) }
        };
        #[cfg(test)]
        let t_blk = std::time::Instant::now();
        let flags = blk_slice[0];
        let lit_mode = flags & 7;
        let lit_sub_cfg = (flags >> 5) & 3;
        let high_prec = (flags & 0x80) != 0;
        let has_align4 = (flags & 8) != 0;
        let has_tok_pos4 = (flags & 16) != 0;
        let has_tok_prev = lit_mode != 4 && (flags & 32) != 0;
        if (lit_mode != 4 && (flags & 0x40) != 0) || (has_tok_pos4 && has_tok_prev) {
            return dec_err("unknown block flags");
        }
        let mut bp: usize = 1;
        let Some(n_lits_u32) = get_varint_u32(blk_slice, &mut bp) else {
            return dec_err("truncated block subheader");
        };
        let Some(n_seqs_u32) = get_varint_u32(blk_slice, &mut bp) else {
            return dec_err("truncated block subheader");
        };
        let n_lits = n_lits_u32 as usize;
        let n_seqs = n_seqs_u32 as usize;
        let mut n_offs = [0usize; 4];
        let mut n_a4 = 0usize;
        let mut last_ll = n_lits_u32;
        let mut ell_sz = 0usize;
        let mut eml_sz = 0usize;
        let mut eb_sz = 0usize;
        if n_seqs == 0 {
            if has_tok_prev {
                return dec_err("unknown block flags");
            }
            if has_align4 || has_tok_pos4 || n_lits != blk_len {
                return dec_err("corrupt block counts");
            }
        } else {
            for ls in 0..4 {
                let Some(v) = get_varint_u32(blk_slice, &mut bp) else {
                    return dec_err("truncated block subheader");
                };
                n_offs[ls] = v as usize;
            }
            if has_align4 {
                let Some(v) = get_varint_u32(blk_slice, &mut bp) else {
                    return dec_err("truncated block subheader");
                };
                n_a4 = v as usize;
            }
            let Some(v_ll) = get_varint_u32(blk_slice, &mut bp) else {
                return dec_err("truncated block subheader");
            };
            let Some(v_ell) = get_varint_u32(blk_slice, &mut bp) else {
                return dec_err("truncated block subheader");
            };
            let Some(v_eml) = get_varint_u32(blk_slice, &mut bp) else {
                return dec_err("truncated block subheader");
            };
            let Some(v_eb) = get_varint_u32(blk_slice, &mut bp) else {
                return dec_err("truncated block subheader");
            };
            last_ll = v_ll;
            ell_sz = v_ell as usize;
            eml_sz = v_eml as usize;
            eb_sz = v_eb as usize;

            let tot_offs = n_offs[0]
                .saturating_add(n_offs[1])
                .saturating_add(n_offs[2])
                .saturating_add(n_offs[3]);
            if n_lits > blk_len
                || n_seqs > blk_len
                || tot_offs > n_seqs
                || n_a4 > tot_offs
                || ell_sz > n_seqs
                || eml_sz > n_seqs
                || (last_ll as usize) > blk_len
            {
                return dec_err("corrupt block counts");
            }
        }

        let mut class_shift = 0u32;
        let mut lit_is_o2 = false;
        // Literals decoded into `sc.lits` (modes 0, 1 and 7): all of them, or the `need`
        // first ones (modes 0 and 1) in the block that holds `stop`.
        let mut n_lits_dec = n_lits;
        if lit_mode <= 1 {
            ensure_len(&mut sc.lits, n_lits + 528, &mut sc.room)?;
            n_lits_dec = n_lits.min(need);
            let target_pb: u8 = if high_prec { 12 } else { 11 };
            let mut lit01_valid = sc.table_hist.lit01_pb == target_pb;
            let ok = if high_prec {
                rans4_decode_prefix_with_hist::<12>(
                    blk_slice,
                    &mut bp,
                    &mut sc.lits[..n_lits],
                    n_lits,
                    n_lits_dec,
                    256,
                    &mut sc.rtab12,
                    Some((&mut lit01_valid, &mut sc.table_hist.lit01)),
                )
            } else {
                rans4_decode_prefix_with_hist::<11>(
                    blk_slice,
                    &mut bp,
                    &mut sc.lits[..n_lits],
                    n_lits,
                    n_lits_dec,
                    256,
                    &mut sc.rtab11,
                    Some((&mut lit01_valid, &mut sc.table_hist.lit01)),
                )
            };
            if !ok {
                return dec_err("corrupt literal stream");
            }
            if lit01_valid {
                sc.table_hist.lit01_pb = target_pb;
            }
            sc.lits[n_lits_dec..n_lits_dec + 528].fill(0);
        } else {
            let nctx = if lit_mode <= 3 {
                if bp >= blk_slice.len() {
                    return dec_err("truncated ctx map");
                }
                let hdr = blk_slice[bp];
                bp += 1;
                let max_k = if lit_mode == 2 { 63 } else { 31 };
                if (1..=max_k).contains(&(hdr as usize)) {
                    let k = hdr as usize;
                    if bp + k > blk_slice.len() {
                        return dec_err("corrupt ctx map");
                    }
                    sc.prev_to_ctx.fill(k as u8);
                    for i in 0..k {
                        sc.prev_to_ctx[blk_slice[bp + i] as usize] = i as u8;
                    }
                    bp += k;
                    k + 1
                } else if (0x80..=0xBF).contains(&hdr) {
                    let nctx = usize::from(hdr & 0x3F) + 1;
                    if nctx < 2
                        || nctx > max_k + 1
                        || !unpack_kl_ctx_map(blk_slice, &mut bp, nctx, &mut sc.prev_to_ctx)
                    {
                        return dec_err("corrupt ctx map");
                    }
                    sc.table_hist.lit_map = sc.prev_to_ctx;
                    sc.table_hist.lit_map_nctx = nctx as u8;
                    sc.table_hist.lit_map_valid = true;
                    nctx
                } else if hdr == 0xC0 {
                    if !sc.table_hist.lit_map_valid
                        || !(2..=max_k + 1).contains(&(sc.table_hist.lit_map_nctx as usize))
                    {
                        return dec_err("corrupt ctx map");
                    }
                    sc.prev_to_ctx = sc.table_hist.lit_map;
                    sc.table_hist.lit_map_nctx as usize
                } else if lit_mode == 2 && hdr == 0xC1 {
                    if !sc.table_hist.lit_o2_map_valid
                        || !matches!(sc.table_hist.lit_o2_map_nctx, 16 | 32 | 64)
                    {
                        return dec_err("corrupt ctx map");
                    }
                    sc.o2_to_ctx = sc.table_hist.lit_o2_map;
                    lit_is_o2 = true;
                    sc.table_hist.lit_o2_map_nctx as usize
                } else if lit_mode == 2 && (0xC2..=0xC4).contains(&hdr) {
                    let nctx = match hdr {
                        0xC2 => 16usize,
                        0xC3 => 32usize,
                        _ => 64usize,
                    };
                    if !unpack_kl_o2_map(blk_slice, &mut bp, nctx, &mut sc.o2_to_ctx) {
                        return dec_err("corrupt ctx map");
                    }
                    sc.table_hist.lit_o2_map = sc.o2_to_ctx;
                    sc.table_hist.lit_o2_map_nctx = nctx as u8;
                    sc.table_hist.lit_o2_map_valid = true;
                    lit_is_o2 = true;
                    nctx
                } else {
                    return dec_err("corrupt ctx map");
                }
            } else if lit_mode == 6 || lit_mode == 7 {
                let Some(&shift) = blk_slice.get(bp) else {
                    return dec_err("truncated class shift");
                };
                bp += 1;
                if !(CLASS_SHIFT_MIN..=CLASS_SHIFT_MAX).contains(&shift) {
                    return dec_err("corrupt class shift");
                }
                class_shift = u32::from(shift);
                256 >> shift
            } else if lit_mode == 4 {
                class_shift = u32::from(lit_sub_cfg);
                pos_sub_params(lit_sub_cfg).0
            } else {
                32
            };

            let Some(pb) = check_ctx_pb(nctx, high_prec) else {
                return dec_err("corrupt high-precision literal context count");
            };
            if sc.ctx_lut_pb != pb {
                sc.ctx_lut_synced.fill(false);
                sc.ctx_lut_pb = pb;
            }
            if pb == 10 {
                let hist = Some((
                    &mut sc.table_hist.lit_ctx_pb,
                    &mut sc.table_hist.lit_ctx,
                    &mut sc.ctx_lut_synced,
                ));
                if lit_mode == 7 {
                    ensure_len(&mut sc.lits, n_lits + 528, &mut sc.room)?;
                    if !rans4q_class_decode::<10>(
                        blk_slice,
                        &mut bp,
                        &mut sc.lits[..n_lits],
                        n_lits,
                        class_shift,
                        &mut sc.ctx_dec.luts,
                        hist,
                    ) {
                        return dec_err("corrupt quartered literal stream");
                    }
                    sc.lits[n_lits..n_lits + 528].fill(0);
                } else if !sc.ctx_dec.init_with_hist_pb::<10>(blk_slice, &mut bp, nctx, hist) {
                    let err_msg = match lit_mode {
                        2 | 3 => "corrupt ctx literal stream",
                        6 => "corrupt class literal stream",
                        _ => "corrupt pos ctx literal stream",
                    };
                    return dec_err(err_msg);
                }
            } else {
                init_ctx_hp_stream(
                    lit_mode,
                    pb,
                    nctx,
                    class_shift,
                    n_lits,
                    blk_slice,
                    &mut bp,
                    sc,
                )?;
            }
        }

        let n_seqs_dec = n_seqs.min(need);
        let mut n_tok_ctx = [0usize; 8];
        let mut tok_ctx_offs = [0usize; 8];
        let mut active_tok_ctx = 0usize;
        let eb_slice: &[u8];
        if n_seqs > 0 {
            if has_tok_pos4 {
                let (Some(c0), Some(c1), Some(c2)) = (
                    get_varint_u32(blk_slice, &mut bp),
                    get_varint_u32(blk_slice, &mut bp),
                    get_varint_u32(blk_slice, &mut bp),
                ) else {
                    return dec_err("truncated tok_pos4 counts");
                };
                let (c0, c1, c2) = (c0 as usize, c1 as usize, c2 as usize);
                let Some(sum012) = c0.checked_add(c1).and_then(|s| s.checked_add(c2)) else {
                    return dec_err("corrupt tok_pos4 counts");
                };
                let Some(c3) = n_seqs.checked_sub(sum012) else {
                    return dec_err("corrupt tok_pos4 counts");
                };
                n_tok_ctx[..4].copy_from_slice(&[c0, c1, c2, c3]);
                active_tok_ctx = 4;
                ensure_len(&mut sc.tokens, n_seqs + 129, &mut sc.room)?;
                let mut off = 0usize;
                for p4 in 0..4 {
                    tok_ctx_offs[p4] = off;
                    let full = n_tok_ctx[p4];
                    let cnt = full.min(need);
                    n_tok_ctx[p4] = cnt;
                    if !rans4_decode_prefix_with_hist::<12>(
                        blk_slice,
                        &mut bp,
                        &mut sc.tokens[off..off + full],
                        full,
                        cnt,
                        244,
                        &mut sc.rtab12,
                        Some((&mut sc.table_hist.tok_p4_valid[p4], &mut sc.table_hist.tok_p4[p4])),
                    ) {
                        return dec_err("corrupt tok_pos4 stream");
                    }
                    sc.tokens[off + cnt..off + cnt + 32].fill(0);
                    off += cnt + 32;
                }
            } else if has_tok_prev {
                let Some(&tp_hdr) = blk_slice.get(bp) else {
                    return dec_err("truncated tok_prev header");
                };
                bp += 1;
                let nctx = match tp_hdr {
                    0x00 => {
                        for i in 0..256 {
                            sc.tok_prev_map[i] = (i >> 6) as u8;
                        }
                        4usize
                    }
                    0x01 => {
                        for i in 0..256 {
                            sc.tok_prev_map[i] = (i >> 5) as u8;
                        }
                        8usize
                    }
                    0x83 | 0x87 => {
                        let nc = if tp_hdr == 0x83 { 4usize } else { 8usize };
                        if !unpack_tok_prev_map(blk_slice, &mut bp, nc, &mut sc.tok_prev_map) {
                            return dec_err("corrupt tok_prev map");
                        }
                        sc.table_hist.tok_prev_map = sc.tok_prev_map;
                        sc.table_hist.tok_prev_map_nctx = nc as u8;
                        sc.table_hist.tok_prev_map_valid = true;
                        nc
                    }
                    0xC0 => {
                        if !sc.table_hist.tok_prev_map_valid
                            || !matches!(sc.table_hist.tok_prev_map_nctx, 4 | 8)
                        {
                            return dec_err("corrupt tok_prev map");
                        }
                        sc.tok_prev_map = sc.table_hist.tok_prev_map;
                        sc.table_hist.tok_prev_map_nctx as usize
                    }
                    _ => return dec_err("corrupt tok_prev header"),
                };
                let mut sum = 0usize;
                for c in 0..nctx - 1 {
                    let Some(v) = get_varint_u32(blk_slice, &mut bp) else {
                        return dec_err("truncated tok_prev counts");
                    };
                    let cnt = v as usize;
                    let Some(ns) = sum.checked_add(cnt) else {
                        return dec_err("corrupt tok_prev counts");
                    };
                    n_tok_ctx[c] = cnt;
                    sum = ns;
                }
                let Some(last_cnt) = n_seqs.checked_sub(sum) else {
                    return dec_err("corrupt tok_prev counts");
                };
                n_tok_ctx[nctx - 1] = last_cnt;
                active_tok_ctx = nctx;
                ensure_len(&mut sc.tokens, n_seqs + nctx * 32 + 1, &mut sc.room)?;
                let mut off = 0usize;
                for c in 0..nctx {
                    tok_ctx_offs[c] = off;
                    let full = n_tok_ctx[c];
                    let cnt = full.min(need);
                    n_tok_ctx[c] = cnt;
                    if !rans4_decode_prefix_with_hist::<12>(
                        blk_slice,
                        &mut bp,
                        &mut sc.tokens[off..off + full],
                        full,
                        cnt,
                        244,
                        &mut sc.rtab12,
                        Some((
                            &mut sc.table_hist.tok_prev_valid[c],
                            &mut sc.table_hist.tok_prev[c],
                        )),
                    ) {
                        return dec_err("corrupt tok_prev stream");
                    }
                    sc.tokens[off + cnt..off + cnt + 32].fill(0);
                    off += cnt + 32;
                }
            } else {
                ensure_len(&mut sc.tokens, n_seqs, &mut sc.room)?;
                if !rans4_decode_prefix_with_hist::<12>(
                    blk_slice,
                    &mut bp,
                    &mut sc.tokens[..n_seqs],
                    n_seqs,
                    n_seqs_dec,
                    244,
                    &mut sc.rtab12,
                    Some((&mut sc.table_hist.tok_valid, &mut sc.table_hist.tok)),
                ) {
                    return dec_err("corrupt token stream");
                }
            }
            for ls in 0..4 {
                let full = n_offs[ls];
                n_offs[ls] = full.min(need);
                ensure_len(&mut sc.off_slots[ls], full + 34, &mut sc.room)?;
                if !rans4_decode_prefix_with_hist::<10>(
                    blk_slice,
                    &mut bp,
                    &mut sc.off_slots[ls][..full],
                    full,
                    n_offs[ls],
                    64,
                    &mut sc.rtab10,
                    Some((&mut sc.table_hist.off_valid[ls], &mut sc.table_hist.off[ls])),
                ) {
                    return dec_err("corrupt offset stream");
                }
                sc.off_slots[ls][n_offs[ls]..n_offs[ls] + 34].fill(0);
            }
            if has_align4 {
                let full = n_a4;
                n_a4 = full.min(need);
                ensure_len(&mut sc.align4, full + 32, &mut sc.room)?;
                if !rans4_decode_prefix_with_hist::<10>(
                    blk_slice,
                    &mut bp,
                    &mut sc.align4[..full],
                    full,
                    n_a4,
                    16,
                    &mut sc.rtab10,
                    Some((&mut sc.table_hist.align4_valid, &mut sc.table_hist.align4)),
                ) {
                    return dec_err("corrupt align4 stream");
                }
                sc.align4[n_a4..n_a4 + 32].fill(0);
            }
            let (ell_full, eml_full) = (ell_sz, eml_sz);
            ell_sz = ell_full.min(need);
            eml_sz = eml_full.min(need);
            ensure_len(&mut sc.extra_ll, ell_full + 32, &mut sc.room)?;
            ensure_len(&mut sc.extra_ml, eml_full + 32, &mut sc.room)?;
            if !rans4_decode_prefix_with_hist::<10>(
                blk_slice,
                &mut bp,
                &mut sc.extra_ll[..ell_full],
                ell_full,
                ell_sz,
                48,
                &mut sc.rtab10,
                Some((&mut sc.table_hist.ell_valid, &mut sc.table_hist.ell)),
            ) {
                return dec_err("corrupt extra_ll stream");
            }
            sc.extra_ll[ell_sz..ell_sz + 32].fill(0);
            if !rans4_decode_prefix_with_hist::<10>(
                blk_slice,
                &mut bp,
                &mut sc.extra_ml[..eml_full],
                eml_full,
                eml_sz,
                48,
                &mut sc.rtab10,
                Some((&mut sc.table_hist.eml_valid, &mut sc.table_hist.eml)),
            ) {
                return dec_err("corrupt extra_ml stream");
            }
            sc.extra_ml[eml_sz..eml_sz + 32].fill(0);
            if blk_slice.len() - bp != eb_sz {
                return dec_err("corrupt extra_bits size");
            }
            eb_slice = &blk_slice[bp..];
        } else {
            if bp != blk_slice.len() {
                return dec_err("corrupt literal-only block size");
            }
            eb_slice = &[];
        }
        // SAFETY: `blk_len <= out_end - out_p` was checked for this block.
        let blk_end_p = unsafe { out_p.add(blk_len) };

        let tok_mode: u8 = if has_tok_pos4 {
            1
        } else if has_tok_prev {
            2
        } else {
            0
        };
        let tokens_s: &[u8] = if n_seqs == 0 || tok_mode != 0 {
            &[]
        } else {
            &sc.tokens[..n_seqs_dec]
        };
        let tok_slices: [&[u8]; 8] = core::array::from_fn(|c| {
            if n_seqs > 0 && c < active_tok_ctx {
                &sc.tokens[tok_ctx_offs[c]..tok_ctx_offs[c] + n_tok_ctx[c] + 33]
            } else {
                &[]
            }
        });
        // Mode 7 has its literals in `sc.lits` by now, as mode 0 does: same loop.
        // Order-2 clustered raw (`lit_mode == 2`, `lit_is_o2`) takes the free `loop_mode == 7`.
        let loop_mode = if lit_mode == 7 {
            0
        } else if lit_is_o2 {
            7
        } else {
            lit_mode
        };
        let lits_s = if loop_mode <= 1 {
            &sc.lits[..n_lits_dec + 528]
        } else {
            &[]
        };
        let off_slices: [&[u8]; 4] = if n_seqs > 0 {
            [
                &sc.off_slots[0][..n_offs[0] + 34],
                &sc.off_slots[1][..n_offs[1] + 34],
                &sc.off_slots[2][..n_offs[2] + 34],
                &sc.off_slots[3][..n_offs[3] + 34],
            ]
        } else {
            [&[], &[], &[], &[]]
        };
        let align4_s = if has_align4 {
            &sc.align4[..n_a4 + 32]
        } else {
            &[]
        };
        let ell_s = if n_seqs > 0 {
            &sc.extra_ll[..ell_sz + 32]
        } else {
            &[]
        };
        let eml_s = if n_seqs > 0 {
            &sc.extra_ml[..eml_sz + 32]
        } else {
            &[]
        };

        macro_rules! run_loop {
            ($lm:expr, $a4:expr, $tok:expr, $pb:expr) => {
                decode_block_loop::<$lm, $a4, $tok, $pb>(
                    has_align4, dst_base, &mut out_p, blk_end_p, stop_p, &mut rep, n_seqs_dec, tokens_s,
                    &tok_slices, n_tok_ctx, &sc.tok_prev_map, lits_s, n_lits_dec, &sc.ctx_dec,
                    blk_slice, &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift, &off_slices,
                    n_offs, align4_s, n_a4, ell_s, ell_sz, eml_s, eml_sz, eb_slice, last_ll,
                )?
            };
        }
        macro_rules! dispatch_loop_pb {
            // Flag bit 5 belongs to `lit_sub_cfg` in mode 4, so `has_tok_prev` is never set there.
            (4, $a4:expr, $pb:expr) => {{
                match tok_mode {
                    0 => run_loop!(4, $a4, 0, $pb),
                    1 => run_loop!(4, $a4, 1, $pb),
                    _ => return dec_err("invalid block mode key"),
                }
            }};
            ($lm:expr, $a4:expr, $pb:expr) => {{
                match tok_mode {
                    0 => run_loop!($lm, $a4, 0, $pb),
                    1 => run_loop!($lm, $a4, 1, $pb),
                    _ => run_loop!($lm, $a4, 2, $pb),
                }
            }};
        }
        // SAFETY: `dst_base..blk_end_p` is inside `dst` (`blk_len <= out_end - out_p`) and
        // `dst_base..out_p` was written by earlier blocks; each stream slice above carries the
        // required zeroed padding (including all active `tok_slices` when `tok_mode != 0`);
        // `rans4_decode_with_hist` bounds symbols by `nsym`; `rep[0] >= 1`; and when
        // `lit_mode >= 2`, `sc.ctx_dec` was initialized from `blk_slice` matching `prev_to_ctx`,
        // `o2_to_ctx`, positional width, or `256 >> class_shift`.
        #[cfg(test)]
        let (t_loop, prof_key) = (
            std::time::Instant::now(),
            (
                loop_mode,
                if loop_mode <= 1 { if high_prec { 12 } else { 11 } } else { sc.ctx_dec.prob_bits },
                tok_mode,
                has_align4,
                n_seqs == 0,
            ),
        );
        unsafe {
            if loop_mode == 0 {
                if has_align4 {
                    dispatch_loop_pb!(0, 1, 10);
                } else {
                    dispatch_loop_pb!(0, 0, 10);
                }
            } else if loop_mode == 1 {
                dispatch_loop_pb!(1, 2, 10);
            } else if n_seqs == 0 && need != usize::MAX {
                decode_lit_only_ctx_prefix(
                    loop_mode, dst_base, &mut out_p, blk_end_p, rep[0], need, &sc.ctx_dec,
                    blk_slice, &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift,
                )?;
            } else if n_seqs == 0 && sc.ctx_dec.prob_bits != 10 {
                let r0 = rep[0];
                match (loop_mode, sc.ctx_dec.prob_bits) {
                    (2, 12) => decode_lit_only_ctx::<2, 12>(
                        dst_base, &mut out_p, blk_end_p, r0, n_lits, &sc.ctx_dec, blk_slice,
                        &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift,
                    )?,
                    (4, 12) => decode_lit_only_ctx::<4, 12>(
                        dst_base, &mut out_p, blk_end_p, r0, n_lits, &sc.ctx_dec, blk_slice,
                        &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift,
                    )?,
                    (6, 12) => decode_lit_only_ctx::<6, 12>(
                        dst_base, &mut out_p, blk_end_p, r0, n_lits, &sc.ctx_dec, blk_slice,
                        &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift,
                    )?,
                    (7, 12) => decode_lit_only_ctx::<7, 12>(
                        dst_base, &mut out_p, blk_end_p, r0, n_lits, &sc.ctx_dec, blk_slice,
                        &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift,
                    )?,
                    (2..=7, 11 | 12) => decode_lit_only_ctx_dyn(
                        loop_mode as u8, dst_base, &mut out_p, blk_end_p, r0, n_lits, &sc.ctx_dec,
                        blk_slice, &sc.prev_to_ctx, &sc.o2_to_ctx, class_shift,
                    )?,
                    _ => return dec_err("invalid block mode key"),
                }
            } else {
                match (loop_mode, sc.ctx_dec.prob_bits) {
                    (2, 10) => dispatch_loop_pb!(2, 2, 10),
                    (3, 10) => dispatch_loop_pb!(3, 2, 10),
                    (4, 10) => dispatch_loop_pb!(4, 2, 10),
                    (5, 10) => dispatch_loop_pb!(5, 2, 10),
                    (6, 10) => dispatch_loop_pb!(6, 2, 10),
                    (7, 10) => dispatch_loop_pb!(7, 2, 10),
                    (2, 11) => dispatch_loop_pb!(2, 2, 11),
                    (3, 11) => dispatch_loop_pb!(3, 2, 11),
                    (4, 11) => dispatch_loop_pb!(4, 2, 11),
                    (5, 11) => dispatch_loop_pb!(5, 2, 11),
                    (6, 11) => dispatch_loop_pb!(6, 2, 11),
                    (7, 11) => dispatch_loop_pb!(7, 2, 11),
                    (2, 12) => dispatch_loop_pb!(2, 2, 12),
                    (3, 12) => dispatch_loop_pb!(3, 2, 12),
                    (4, 12) => dispatch_loop_pb!(4, 2, 12),
                    (6, 12) => dispatch_loop_pb!(6, 2, 12),
                    (7, 12) => dispatch_loop_pb!(7, 2, 12),
                    _ => return dec_err("invalid block mode key"),
                }
            }
        }
        #[cfg(test)]
        dec_prof::push(dec_prof::Rec {
            key: prof_key,
            blk_len,
            n_lits,
            n_seqs,
            streams_ns: (t_loop - t_blk).as_nanos() as u64,
            loop_ns: t_loop.elapsed().as_nanos() as u64,
        });
        if truncated && (out_p as usize) - (dst_base as usize) >= stop {
            break;
        }
    }

    sum_up(out_p);

    // Bytes known to be initialized: all of `dst`, or at least `stop` for a prefix.
    let done_len = if truncated {
        if (out_p as usize) - (dst_base as usize) < stop {
            return dec_err("truncated UL chunk prefix");
        }
        stop
    } else {
        orig_len
    };
    if bcj_nsegs > 0 {
        // A prefix ends on a filter segment boundary (or at the end of the chunk), so the
        // segments it filters are whole.
        if truncated && stop % BCJ_SEG_SIZE != 0 {
            return Err(Error::InvalidInput("UL chunk prefix splits a BCJ segment".into()));
        }
        // SAFETY: the block loop has ended with `out_p == out_end` (`orig_len` bytes
        // initialized), or, for a prefix, with `out_p - dst_base >= stop` (checked above).
        let init_dst = unsafe { core::slice::from_raw_parts_mut(dst_base, done_len) };
        for (s, seg) in init_dst.chunks_mut(BCJ_SEG_SIZE).enumerate() {
            if s < bcj_nsegs && (bcj_mask[s >> 3] & (1u8 << (s & 7))) != 0 {
                bcj_x86_decode(seg);
            }
            if let Some(crc) = &mut crc {
                **crc = crc32_update(**crc, seg);
            }
        }
    }

    if !truncated && p != end {
        return dec_err("trailing bytes in UL chunk");
    }
    Ok(())
}

/// The block layout of a coded chunk, read from its headers alone: what a prefix decode
/// needs before it decodes anything.
struct ChunkLayout {
    /// Decoded length of the whole chunk.
    total: usize,
    /// Whether the x86 filter is on for some segment.
    bcj: bool,
    /// End offset (in decoded bytes) of every block, in order.
    blk_ends: Vec<usize>,
}

/// Walks the framing of a coded chunk (flags, filter header, block headers and sizes) without
/// decoding a block. It rejects what `decompress_chunk` would reject in these headers:
/// truncation, zero-length blocks, unknown block modes and bytes past the last block.
fn scan_chunk(src: &[u8]) -> Result<ChunkLayout> {
    let end = src.len();
    let Some(&chunk_flags) = src.first() else {
        return dec_err("truncated chunk flags");
    };
    let mut p = 1usize;
    let mut bcj_nsegs = 0usize;
    if (chunk_flags & 1) != 0 {
        if end - p < 4 {
            return dec_err("truncated bcj header");
        }
        bcj_nsegs = get_u32(&src[p..]) as usize;
        p += 4;
        let mbytes = bcj_nsegs
            .checked_add(7)
            .ok_or_else(|| Error::CorruptStream("corrupt bcj segment count".into()))?
            >> 3;
        if end - p < mbytes {
            return dec_err("truncated bcj bitmap");
        }
        p += mbytes;
    }
    let mut total = 0usize;
    let mut blk_ends = Vec::new();
    while p < end {
        if end - p < 5 {
            return dec_err("truncated block header");
        }
        let blk_len = get_u32(&src[p..]) as usize;
        let mode = src[p + 4];
        p += 5;
        if blk_len == 0 {
            return dec_err("invalid block length");
        }
        let body = match mode {
            0 => blk_len,
            1 | fast_block::MODE => {
                if end - p < 4 {
                    return dec_err("truncated compressed block size");
                }
                let csize = get_u32(&src[p..]) as usize;
                p += 4;
                if csize == 0 {
                    return dec_err("truncated block subheader");
                }
                csize
            }
            _ => return dec_err("unknown block mode"),
        };
        if end - p < body {
            return dec_err(if mode == 0 { "truncated raw block" } else { "truncated compressed block" });
        }
        p += body;
        total = total
            .checked_add(blk_len)
            .filter(|&t| t <= isize::MAX as usize)
            .ok_or_else(|| Error::CorruptStream("invalid block length".into()))?;
        blk_ends.push(total);
    }
    if bcj_nsegs > total.div_ceil(BCJ_SEG_SIZE) {
        return dec_err("corrupt bcj segment count");
    }
    Ok(ChunkLayout { total, bcj: bcj_nsegs > 0, blk_ends })
}

/// Decodes the first `prefix_len` bytes of a chunk coded by [`ClCodec`]; see
/// [`ClCodec::decompress_chunk_prefix`].
fn decode_chunk_prefix(
    src: &[u8],
    prefix_len: usize,
    mut sc: DecompressScratch,
) -> Result<Vec<u8>> {
    let layout = scan_chunk(src)?;
    if prefix_len > layout.total {
        return Err(Error::InvalidInput(format!(
            "prefix of {prefix_len} bytes asked from a {}-byte UL chunk",
            layout.total
        )));
    }
    // The x86 filter works on whole 256 KiB segments: decode up to the end of the last one
    // the prefix touches.
    let stop = if layout.bcj {
        prefix_len.next_multiple_of(BCJ_SEG_SIZE).min(layout.total)
    } else {
        prefix_len
    };
    if stop == layout.total {
        let mut out = decode_chunk(src, layout.total, sc)?;
        out.truncate(prefix_len);
        return Ok(out);
    }
    if stop == 0 {
        return Ok(Vec::new());
    }
    // The decoded part ends with the block that holds byte `stop - 1`.
    let blk = layout.blk_ends.partition_point(|&e| e < stop);
    let dst_len = layout.blk_ends[blk];
    let mut out = Vec::with_capacity(dst_len);
    decompress_chunk_upto(src, &mut out.spare_capacity_mut()[..dst_len], &mut sc, stop, layout.total, None)?;
    // SAFETY: `decompress_chunk_upto` initialized at least `stop >= prefix_len` bytes.
    unsafe { out.set_len(prefix_len) };
    Ok(out)
}

#[inline(always)]
fn chunk_size_for_level(level: i32) -> usize {
    if level <= 3 {
        4 * 1024 * 1024
    } else if level <= 5 {
        8 * 1024 * 1024
    } else if level == 6 {
        16 * 1024 * 1024
    } else if level == 7 {
        32 * 1024 * 1024
    } else if level == 8 {
        64 * 1024 * 1024
    } else {
        128 * 1024 * 1024
    }
}

enum WorkerEncState {
    Fast(FastWorkerState),
    FastOpt(FastOptState),
    Opt(Box<OptWorkerState>),
}

impl WorkerEncState {
    fn for_level(level: i32) -> Self {
        if level <= 3 {
            Self::Fast(FastWorkerState::new())
        } else if matches!(level, 4 | 5) {
            Self::FastOpt(FastOptState::new())
        } else {
            Self::Opt(Box::new(OptWorkerState::new()))
        }
    }
}

/// How one chunk is coded.
#[derive(Clone, Copy)]
struct ChunkOpts {
    level: i32,
    allow_replay: bool,
    /// Levels 5..=9: try the x86 filter on each 256 KiB piece.
    bcj: bool,
    /// Levels 6..=9: largest block. Level 5 has blocks of 128 KiB: less than that says that the plan
    /// is tight, and its tables are smaller instead.
    opt_blk: usize,
}

fn compress_chunk_dispatch(
    src: &[u8],
    level: i32,
    allow_replay: bool,
    out: &mut Vec<u8>,
    state: &mut WorkerEncState,
    bcj_tmp: &mut Vec<u8>,
) {
    let opts = ChunkOpts {
        level,
        allow_replay,
        bcj: true,
        opt_blk: opt_params(level).blk_sz,
    };
    compress_chunk(src, opts, out, state, bcj_tmp);
}

fn compress_chunk(
    src: &[u8],
    opts: ChunkOpts,
    out: &mut Vec<u8>,
    state: &mut WorkerEncState,
    bcj_tmp: &mut Vec<u8>,
) {
    compress_chunk_with_spare(src, opts, None, out, state, bcj_tmp);
}

fn compress_chunk_with_spare(
    src: &[u8],
    opts: ChunkOpts,
    spare: Option<&SpareThreads>,
    out: &mut Vec<u8>,
    state: &mut WorkerEncState,
    bcj_tmp: &mut Vec<u8>,
) {
    let level = opts.level;
    let n = src.len();
    let work: &[u8] = if opts.bcj && level >= 5 && n >= 32768 {
        let nsegs = n.div_ceil(BCJ_SEG_SIZE);
        let mut mask = vec![0u8; (nsegs + 7) >> 3];
        let mut any_bcj = false;
        for s in 0..nsegs {
            let off = s * BCJ_SEG_SIZE;
            let len = BCJ_SEG_SIZE.min(n - off);
            if should_use_bcj_x86(&src[off..off + len]) {
                mask[s >> 3] |= 1u8 << (s & 7);
                any_bcj = true;
            }
        }
        if any_bcj {
            out.push(1);
            put_u32(out, nsegs as u32);
            out.extend_from_slice(&mask);
            bcj_tmp.clear();
            bcj_tmp.extend_from_slice(src);
            for s in 0..nsegs {
                if (mask[s >> 3] & (1u8 << (s & 7))) != 0 {
                    let off = s * BCJ_SEG_SIZE;
                    let len = BCJ_SEG_SIZE.min(n - off);
                    bcj_x86_encode(&mut bcj_tmp[off..off + len]);
                }
            }
            bcj_tmp.as_slice()
        } else {
            out.push(0);
            src
        }
    } else {
        out.push(0);
        src
    };

    match state {
        WorkerEncState::Fast(st) => {
            if level <= 1 {
                compress_chunk_l1(work, out, st);
            } else if level == 2 {
                compress_chunk_l2(work, out, st);
            } else {
                compress_chunk_l3(work, out, st);
            }
        }
        WorkerEncState::FastOpt(st) => {
            fast_opt::compress_chunk(work, level, opts.opt_blk < fast_block::MAX_BLOCK, out, st);
        }
        WorkerEncState::Opt(st) => {
            compress_chunk_opt_with_spare(work, level, opts.opt_blk, opts.allow_replay, spare, out, st);
        }
    }
}

enum InputBuf<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> InputBuf<'a> {
    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

pub fn compress_owned(data: Vec<u8>, level: i32, threads: usize) -> Vec<u8> {
    compress_impl(InputBuf::Owned(data), level, threads)
}

pub fn compress(data: &[u8], level: i32, threads: usize) -> Vec<u8> {
    compress_impl(InputBuf::Borrowed(data), level, threads)
}

fn compress_impl(mut input: InputBuf<'_>, level: i32, threads: usize) -> Vec<u8> {
    let level = level.clamp(1, 9);
    let threads = crate::worker_count(threads);
    let n = input.as_slice().len();
    let crc = crc32(input.as_slice());

    if n == 0 {
        let mut out = Vec::with_capacity(UL_HEADER);
        out.extend_from_slice(&[b'U', b'L', UL_VERSION, 1]);
        put_u64(&mut out, 0);
        put_u32(&mut out, crc);
        put_u32(&mut out, 0);
        return out;
    }

    let mut dropped_owned = false;
    let staged_opt: Option<(u8, Vec<u8>)> = match &mut input {
        InputBuf::Owned(v) => {
            let owned = core::mem::take(v);
            let (rid, buf) =
                repr::auto_repr_encode_owned(owned, repr::CODEC_LZ, level, threads);
            if rid != repr::REPR_NONE {
                dropped_owned = true;
                Some((rid, buf))
            } else {
                *v = buf;
                None
            }
        }
        InputBuf::Borrowed(s) => {
            repr::auto_repr_encode_opt(s, repr::CODEC_LZ, level)
        }
    };
    let (repr_id, src): (u8, &[u8]) = match &staged_opt {
        Some((id, buf)) => (*id, buf.as_slice()),
        None => (0, input.as_slice()),
    };
    let sn = src.len();
    let csz = chunk_size_for_level(level);
    let nchunks = if sn == 0 { 0 } else { sn.div_ceil(csz) };
    let allow_replay = level == 9 && repr_id == 0;

    let init_cap = UL_HEADER + 8 * nchunks + (sn / 3).max(1024);
    let mut out = Vec::with_capacity(init_cap);
    out.extend_from_slice(&[b'U', b'L', UL_VERSION, (repr_id & 0x0F) << 1]);
    put_u64(&mut out, n as u64);
    put_u32(&mut out, crc);
    put_u32(&mut out, nchunks as u32);

    let nthreads = threads.min(nchunks);
    if nthreads <= 1 {
        let mut state = WorkerEncState::for_level(level);
        let mut bcj_tmp = Vec::new();
        for c in 0..nchunks {
            let off = c * csz;
            let raw_len = csz.min(sn - off);
            let hdr_pos = out.len();
            put_u32(&mut out, raw_len as u32);
            put_u32(&mut out, 0);
            let body_start = out.len();
            compress_chunk_dispatch(
                &src[off..off + raw_len],
                level,
                allow_replay,
                &mut out,
                &mut state,
                &mut bcj_tmp,
            );
            let comp_len = (out.len() - body_start) as u32;
            out[hdr_pos + 4..hdr_pos + 8].copy_from_slice(&comp_len.to_le_bytes());
        }
    } else {
        let next = AtomicUsize::new(0);
        struct SharedOut {
            out: Vec<u8>,
            waiting: Vec<Option<Vec<u8>>>,
            next_out: usize,
        }
        let shared = Mutex::new(SharedOut {
            out,
            waiting: (0..nchunks).map(|_| None).collect(),
            next_out: 0,
        });

        std::thread::scope(|scope| {
            for _ in 0..nthreads {
                scope.spawn(|| {
                    let mut state = WorkerEncState::for_level(level);
                    let mut bcj_tmp = Vec::new();
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= nchunks {
                            break;
                        }
                        let off = c * csz;
                        let raw_len = csz.min(sn - off);
                        let mut chunk = Vec::with_capacity((raw_len / 3).max(1024));
                        compress_chunk_dispatch(
                            &src[off..off + raw_len],
                            level,
                            allow_replay,
                            &mut chunk,
                            &mut state,
                            &mut bcj_tmp,
                        );
                        let mut guard = lock_pipe(&shared);
                        guard.waiting[c] = Some(chunk);
                        loop {
                            let idx = guard.next_out;
                            if idx >= nchunks {
                                break;
                            }
                            let Some(ch) = guard.waiting[idx].take() else {
                                break;
                            };
                            let rlen = csz.min(sn - idx * csz) as u32;
                            put_u32(&mut guard.out, rlen);
                            put_u32(&mut guard.out, ch.len() as u32);
                            guard.out.extend_from_slice(&ch);
                            guard.next_out += 1;
                        }
                    }
                });
            }
        });

        out = into_inner_pipe(shared).out;
    }

    if out.len() >= n + UL_HEADER {
        let orig_recovered;
        // `dropped_owned` implies `staged_opt` is `Some` (the owned input was moved into it).
        let orig_slice: &[u8] = match staged_opt {
            Some((id, buf)) if dropped_owned => {
                match repr::auto_repr_decode_owned(id, buf) {
                    Ok(v) if v.len() == n => {
                        orig_recovered = v;
                        &orig_recovered
                    }
                    _ => return out,
                }
            }
            other => {
                drop(other);
                input.as_slice()
            }
        };
        let mut stored = Vec::with_capacity(UL_HEADER + n);
        stored.extend_from_slice(&[b'U', b'L', UL_VERSION, 1]);
        put_u64(&mut stored, n as u64);
        put_u32(&mut stored, crc);
        put_u32(&mut stored, 0);
        stored.extend_from_slice(orig_slice);
        return stored;
    }
    out
}

struct ChunkInfo<'a> {
    src: &'a [u8],
    raw: usize,
}

/// What the ceiling errors call the archive.
const UL_ARCHIVE: &str = "this UL archive";

/// [`decompress_with_limit`] without a ceiling.
pub fn decompress(data: &[u8], threads: usize) -> Result<Vec<u8>> {
    decompress_with_limit(data, threads, usize::MAX)
}

/// Decodes a UL archive on `threads` workers, or on fewer when that is what keeps the heap
/// of the call, `data` included, within `max_mem_bytes`.
///
/// # Errors
/// [`Error::InvalidInput`] when a single worker needs more. The message names the size.
pub fn decompress_with_limit(
    data: &[u8],
    threads: usize,
    max_mem_bytes: usize,
) -> Result<Vec<u8>> {
    let threads = crate::worker_count(threads);
    let n = data.len();
    if n < UL_HEADER || data[0] != b'U' || data[1] != b'L' {
        return Err(Error::CorruptStream("not a UL file".into()));
    }
    let ver = data[2];
    if ver != UL_VERSION {
        return Err(Error::Unsupported("unsupported UL version".into()));
    }
    let flags = data[3];
    let orig_size = get_u64(&data[4..]);
    let crc = get_u32(&data[12..]);
    if orig_size > isize::MAX as u64 {
        return Err(Error::CorruptStream("corrupt UL header".into()));
    }
    if (flags & 1) != 0 {
        if (n - UL_HEADER) as u64 != orig_size {
            return Err(Error::CorruptStream("corrupt stored UL".into()));
        }
        crate::check_ceiling(UL_ARCHIVE, n.saturating_add(n - UL_HEADER), max_mem_bytes)?;
        let out = data[UL_HEADER..].to_vec();
        if crc32(&out) != crc {
            return Err(Error::CorruptStream("UL CRC mismatch".into()));
        }
        return Ok(out);
    }

    let repr_id = (flags >> 1) & 0x0F;

    let nchunks = get_u32(&data[16..]) as usize;
    if nchunks > (n - UL_HEADER) / 8 {
        return Err(Error::CorruptStream("corrupt UL chunk count".into()));
    }
    // The chunk whose header starts at `cur`, and where the next one starts.
    let chunk_at = |cur: usize| -> Result<(ChunkInfo<'_>, usize)> {
        if n - cur < 8 {
            return Err(Error::CorruptStream("truncated UL chunk header".into()));
        }
        let raw = get_u32(&data[cur..]) as usize;
        let comp = get_u32(&data[cur + 4..]) as usize;
        let cur = cur + 8;
        if n - cur < comp || (raw > 0 && comp == 0) {
            return Err(Error::CorruptStream("corrupt UL chunk bounds".into()));
        }
        Ok((ChunkInfo { src: &data[cur..cur + comp], raw }, cur + comp))
    };
    // Read every chunk header first: the largest chunk says what a worker needs.
    let mut cur = UL_HEADER;
    let mut staged_size: usize = 0;
    let mut max_raw: usize = 0;
    for _ in 0..nchunks {
        let (chunk, next) = chunk_at(cur)?;
        staged_size = staged_size
            .checked_add(chunk.raw)
            .filter(|&s| s <= isize::MAX as usize)
            .ok_or_else(|| Error::CorruptStream("corrupt UL chunk bounds".into()))?;
        max_raw = max_raw.max(chunk.raw);
        cur = next;
    }
    if cur != n {
        return Err(Error::CorruptStream("UL trailing bytes".into()));
    }
    if repr_id == 0 && staged_size as u64 != orig_size {
        return Err(Error::CorruptStream("UL size mismatch".into()));
    }

    type Job<'a> = (&'a [u8], &'a mut [MaybeUninit<u8>]);
    let table = nchunks.saturating_mul(size_of::<ChunkInfo>() + size_of::<Job>());
    let streams = stream_bytes(grown(max_raw));
    let need = |workers: usize| {
        let decode = (FIXED_BYTES + streams).saturating_mul(workers);
        // Undoing the transform holds its input and its output, once the workers are gone.
        let undo = if repr_id != 0 { orig_size as usize } else { 0 };
        // The archive, its two chunk tables and its output.
        n.saturating_add(table).saturating_add(staged_size).saturating_add(decode.max(undo))
    };
    let nthreads = crate::workers_within(UL_ARCHIVE, threads.min(nchunks), max_mem_bytes, need)?;
    // The stream buffers of a crafted chunk may take what the plan leaves, and no more.
    let room = streams + (max_mem_bytes - need(nthreads)) / nthreads;

    let mut chunks = Vec::with_capacity(nchunks);
    let mut cur = UL_HEADER;
    for _ in 0..nchunks {
        let (chunk, next) = chunk_at(cur)?;
        chunks.push(chunk);
        cur = next;
    }

    // Allocate uninitialized output buffer to avoid a redundant 100 MB zero-fill pass;
    // every byte is verified written (`out_p == out_end`) by `decompress_chunk` before `set_len`.
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(staged_size)
        .map_err(|_| Error::CorruptStream("UL output allocation failed".into()))?;

    let mut fused_crc: Option<u32> = None;
    {
        let spare = &mut out.spare_capacity_mut()[..staged_size];
        if nthreads <= 1 {
            let mut scratch = DecompressScratch::with_room(room);
            let mut dst_off = 0;
            let mut crc_acc = 0u32;
            for ch in &chunks {
                let dst_slice = &mut spare[dst_off..dst_off + ch.raw];
                decompress_chunk(ch.src, dst_slice, &mut scratch)?;
                if repr_id == 0 {
                    // SAFETY: `decompress_chunk` initialized all `ch.raw` bytes of `dst_slice`.
                    let init = unsafe {
                        core::slice::from_raw_parts(dst_slice.as_ptr() as *const u8, ch.raw)
                    };
                    crc_acc = uz_kernels::crc32::crc32_update(crc_acc, init);
                }
                dst_off += ch.raw;
            }
            if repr_id == 0 {
                fused_crc = Some(crc_acc);
            }
        } else {
            let mut jobs: Vec<Job> = Vec::with_capacity(nchunks);
            let mut rest = spare;
            for ch in &chunks {
                let (head, tail) = rest.split_at_mut(ch.raw);
                jobs.push((ch.src, head));
                rest = tail;
            }
            let ok_all = AtomicBool::new(true);
            let queue = Mutex::new(jobs);
            let first_err: Mutex<Option<Error>> = Mutex::new(None);

            std::thread::scope(|scope| {
                for _ in 0..nthreads {
                    scope.spawn(|| {
                        let mut scratch = DecompressScratch::with_room(room);
                        loop {
                            if !ok_all.load(Ordering::Relaxed) {
                                break;
                            }
                            let job = {
                                let mut q = lock_pipe(&queue);
                                q.pop()
                            };
                            let Some((src_s, dst_s)) = job else {
                                break;
                            };
                            if let Err(e) = decompress_chunk(src_s, dst_s, &mut scratch) {
                                ok_all.store(false, Ordering::Relaxed);
                                let mut fe = lock_pipe(&first_err);
                                if fe.is_none() {
                                    *fe = Some(e);
                                }
                                break;
                            }
                        }
                    });
                }
            });

            if !ok_all.load(Ordering::Relaxed) {
                return Err(into_inner_pipe(first_err).unwrap_or_else(|| {
                    Error::CorruptStream("UL parallel chunk decode failed".into())
                }));
            }
        }
    }
    // SAFETY: Every chunk in `0..staged_size` returned `Ok(())`, which guarantees `out_p == out_end`.
    unsafe {
        out.set_len(staged_size);
    }

    let out = if repr_id != 0 {
        let dec = repr::auto_repr_decode_bounded(repr_id, out, orig_size as usize)?;
        if dec.len() as u64 != orig_size {
            return Err(Error::CorruptStream("UL repr size mismatch".into()));
        }
        dec
    } else {
        out
    };
    let computed_crc = match fused_crc {
        Some(c) => c,
        None => crc32(&out),
    };
    if computed_crc != crc {
        return Err(Error::CorruptStream("UL CRC mismatch".into()));
    }
    Ok(out)
}

fn read_chunk_into(reader: &mut impl Read, dst: &mut [u8]) -> Result<usize> {
    let mut total = 0usize;
    while total < dst.len() {
        match reader.read(&mut dst[total..]) {
            Ok(0) => break,
            Ok(k) => total += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(io_err("read error", e)),
        }
    }
    Ok(total)
}

fn read_exact_or_err(reader: &mut impl Read, dst: &mut [u8], msg: &str) -> Result<()> {
    let n = read_chunk_into(reader, dst)?;
    if n != dst.len() {
        return Err(Error::CorruptStream(msg.into()));
    }
    Ok(())
}

/// Streaming UL v7 (`repr_id == 0`) file compressor.
/// Produces a 100% UL v7 wire-compatible archive (byte-identical to `compress` when
/// `repr_id == 0`), using bounded `nw + 2` in-flight chunk buffers and incremental CRC32.
/// Returns `Ok((orig_bytes, comp_bytes))`.
pub fn compress_file_streaming(
    in_path: &str,
    out_path: &str,
    level: i32,
    threads: usize,
) -> Result<(u64, u64)> {
    let level = level.clamp(1, 9);
    let nw = crate::worker_count(threads);
    let csz = chunk_size_for_level(level);
    let allow_replay = level == 9;

    let in_file = File::open(in_path).map_err(|e| io_err(format_args!("open {in_path}"), e))?;
    let out_file =
        File::create(out_path).map_err(|e| io_err(format_args!("create {out_path}"), e))?;
    let mut writer = BufWriter::with_capacity(1 << 20, out_file);

    // 20-byte placeholder UL v7 header (patched via seek(0) once finished).
    let placeholder = [0u8; UL_HEADER];
    writer
        .write_all(&placeholder)
        .map_err(|e| io_err("write header", e))?;

    let mut orig_size: u64 = 0;
    let mut comp_total: u64 = UL_HEADER as u64;
    let mut crc_acc: u32 = 0;
    let mut nchunks: u64 = 0;

    if nw <= 1 {
        let mut reader = BufReader::with_capacity(1 << 20, in_file);
        let mut raw_buf = vec![0u8; csz];
        let mut comp_buf = Vec::with_capacity((csz / 3).max(1024));
        let mut state = WorkerEncState::for_level(level);
        let mut bcj_tmp = Vec::new();
        loop {
            let rlen = read_chunk_into(&mut reader, &mut raw_buf)?;
            if rlen == 0 {
                break;
            }
            orig_size += rlen as u64;
            crc_acc = crc32_update(crc_acc, &raw_buf[..rlen]);
            comp_buf.clear();
            compress_chunk_dispatch(
                &raw_buf[..rlen],
                level,
                allow_replay,
                &mut comp_buf,
                &mut state,
                &mut bcj_tmp,
            );
            writer
                .write_all(&(rlen as u32).to_le_bytes())
                .map_err(|e| io_err("write chunk header", e))?;
            writer
                .write_all(&(comp_buf.len() as u32).to_le_bytes())
                .map_err(|e| io_err("write chunk header", e))?;
            writer
                .write_all(&comp_buf)
                .map_err(|e| io_err("write chunk body", e))?;
            comp_total += 8 + comp_buf.len() as u64;
            nchunks += 1;
        }
    } else {
        struct PipeState {
            in_queue: VecDeque<(usize, Vec<u8>)>,
            in_eof: bool,
            out_ready: BTreeMap<usize, (u32, Vec<u8>)>,
            next_out: usize,
            in_flight: usize,
            total_chunks: Option<usize>,
            aborted: bool,
            first_err: Option<Error>,
        }
        let max_in_flight = nw + 2;
        let pipe = Mutex::new(PipeState {
            in_queue: VecDeque::with_capacity(max_in_flight),
            in_eof: false,
            out_ready: BTreeMap::new(),
            next_out: 0,
            in_flight: 0,
            total_chunks: None,
            aborted: false,
            first_err: None,
        });
        let cv_space = Condvar::new();
        let cv_work = Condvar::new();
        let cv_out = Condvar::new();

        let reader_totals = Mutex::new((0u64, 0u32));
        let stop = || {
            lock_pipe(&pipe).aborted = true;
            cv_space.notify_all();
            cv_work.notify_all();
            cv_out.notify_all();
        };

        std::thread::scope(|scope| {
            let _end = crate::EndOnPanic(&stop);
            // Reader thread: reads chunks, updates CRC, enforces bounded nw + 2 in-flight queue.
            scope.spawn(|| {
                let _end = crate::EndOnPanic(&stop);
                let mut reader = BufReader::with_capacity(1 << 20, in_file);
                let mut idx = 0usize;
                let mut local_orig = 0u64;
                let mut local_crc = 0u32;
                loop {
                    {
                        let mut g = lock_pipe(&pipe);
                        while g.in_flight >= max_in_flight && !g.aborted {
                            g = wait_pipe(&cv_space, g);
                        }
                        if g.aborted {
                            return;
                        }
                    }
                    let mut buf = vec![0u8; csz];
                    let rlen = match read_chunk_into(&mut reader, &mut buf) {
                        Ok(k) => k,
                        Err(e) => {
                            let mut g = lock_pipe(&pipe);
                            g.aborted = true;
                            if g.first_err.is_none() {
                                g.first_err = Some(e);
                            }
                            cv_work.notify_all();
                            cv_out.notify_all();
                            return;
                        }
                    };
                    if rlen == 0 {
                        *lock_pipe(&reader_totals) = (local_orig, local_crc);
                        let mut g = lock_pipe(&pipe);
                        g.in_eof = true;
                        g.total_chunks = Some(idx);
                        cv_work.notify_all();
                        cv_out.notify_all();
                        return;
                    }
                    buf.truncate(rlen);
                    local_orig += rlen as u64;
                    local_crc = crc32_update(local_crc, &buf);
                    {
                        let mut g = lock_pipe(&pipe);
                        if g.aborted {
                            return;
                        }
                        g.in_queue.push_back((idx, buf));
                        g.in_flight += 1;
                        cv_work.notify_one();
                    }
                    idx += 1;
                }
            });

            // Worker threads: compress chunks independently and drop raw input immediately.
            for _ in 0..nw {
                scope.spawn(|| {
                    let _end = crate::EndOnPanic(&stop);
                    let mut state = WorkerEncState::for_level(level);
                    let mut bcj_tmp = Vec::new();
                    loop {
                        let item = {
                            let mut g = lock_pipe(&pipe);
                            while g.in_queue.is_empty() && !g.in_eof && !g.aborted {
                                g = wait_pipe(&cv_work, g);
                            }
                            if g.aborted {
                                return;
                            }
                            match g.in_queue.pop_front() {
                                Some(it) => it,
                                None => return,
                            }
                        };
                        let (idx, raw) = item;
                        #[cfg(test)]
                        crate::pipeline_tests::hit(in_path, idx);
                        let rlen = raw.len() as u32;
                        let mut comp = Vec::with_capacity((raw.len() / 3).max(1024));
                        compress_chunk_dispatch(
                            &raw,
                            level,
                            allow_replay,
                            &mut comp,
                            &mut state,
                            &mut bcj_tmp,
                        );
                        drop(raw);
                        let mut g = lock_pipe(&pipe);
                        if g.aborted {
                            return;
                        }
                        g.out_ready.insert(idx, (rlen, comp));
                        if idx == g.next_out {
                            cv_out.notify_one();
                        }
                    }
                });
            }

            // Main thread: write chunks in strict index order and release in-flight permits.
            loop {
                let ready = {
                    let mut g = lock_pipe(&pipe);
                    loop {
                        if g.aborted {
                            break None;
                        }
                        let want = g.next_out;
                        if let Some(val) = g.out_ready.remove(&want) {
                            g.next_out += 1;
                            break Some(val);
                        }
                        if g.total_chunks == Some(want) {
                            break None;
                        }
                        g = wait_pipe(&cv_out, g);
                    }
                };
                let Some((rlen, comp)) = ready else {
                    break;
                };
                let wres = writer
                    .write_all(&rlen.to_le_bytes())
                    .and_then(|()| writer.write_all(&(comp.len() as u32).to_le_bytes()))
                    .and_then(|()| writer.write_all(&comp));
                comp_total += 8 + comp.len() as u64;
                nchunks += 1;
                drop(comp);
                {
                    let mut g = lock_pipe(&pipe);
                    g.in_flight -= 1;
                    if let Err(e) = wres {
                        g.aborted = true;
                        if g.first_err.is_none() {
                            g.first_err = Some(io_err("write chunk", e));
                        }
                        cv_space.notify_all();
                        cv_work.notify_all();
                        cv_out.notify_all();
                        break;
                    }
                    cv_space.notify_one();
                }
            }
        });

        let st = into_inner_pipe(pipe);
        if let Some(e) = st.first_err {
            drop(writer);
            let _ = std::fs::remove_file(out_path);
            return Err(e);
        }
        let (o, c) = into_inner_pipe(reader_totals);
        orig_size = o;
        crc_acc = c;
    }

    if nchunks > u32::MAX as u64 {
        drop(writer);
        let _ = std::fs::remove_file(out_path);
        return Err(Error::InvalidInput("too many chunks for UL v7 header".into()));
    }

    writer.flush().map_err(|e| io_err("flush output", e))?;
    let mut out_file = writer
        .into_inner()
        .map_err(|e| io_err("flush output", e.into_error()))?;

    // Empty file or incompressible fallback: rewrite as stored UL v7 stream-copy.
    if orig_size == 0 || comp_total >= orig_size.saturating_add(UL_HEADER as u64) {
        out_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| io_err("seek output", e))?;
        out_file
            .set_len(0)
            .map_err(|e| io_err("truncate output", e))?;
        let mut sw = BufWriter::with_capacity(1 << 20, out_file);
        let mut hdr = Vec::with_capacity(UL_HEADER);
        hdr.extend_from_slice(&[b'U', b'L', UL_VERSION, 1]);
        put_u64(&mut hdr, orig_size);
        put_u32(&mut hdr, crc_acc);
        put_u32(&mut hdr, 0);
        sw.write_all(&hdr)
            .map_err(|e| io_err("write stored header", e))?;
        if orig_size > 0 {
            let mut src_f =
                File::open(in_path).map_err(|e| io_err(format_args!("reopen {in_path}"), e))?;
            let copied =
                std::io::copy(&mut src_f, &mut sw).map_err(|e| io_err("stored copy", e))?;
            if copied != orig_size {
                return Err(Error::Io(std::io::Error::other(
                    "input file size changed during stored fallback",
                )));
            }
        }
        sw.flush().map_err(|e| io_err("flush stored output", e))?;
        return Ok((orig_size, orig_size + UL_HEADER as u64));
    }

    // Patch final 20-byte UL v7 header at offset 0.
    let mut hdr = Vec::with_capacity(UL_HEADER);
    hdr.extend_from_slice(&[b'U', b'L', UL_VERSION, 0]);
    put_u64(&mut hdr, orig_size);
    put_u32(&mut hdr, crc_acc);
    put_u32(&mut hdr, nchunks as u32);
    out_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| io_err("seek header", e))?;
    out_file
        .write_all(&hdr)
        .map_err(|e| io_err("patch header", e))?;
    out_file.flush().map_err(|e| io_err("flush header", e))?;
    Ok((orig_size, comp_total))
}

/// Walks the chunk headers of a UL file.
#[derive(Clone, Copy)]
struct ChunkWalk {
    /// Bytes of the file after the last chunk read.
    rem_in: u64,
    /// Bytes of the declared original size that the chunks read so far do not cover.
    rem_out: u64,
}

impl ChunkWalk {
    /// Raw and coded size of the next chunk, whose body follows in `reader`.
    fn next(&mut self, reader: &mut impl Read) -> Result<(usize, usize)> {
        if self.rem_in < 8 {
            return dec_err("truncated UL chunk header");
        }
        let mut chdr = [0u8; 8];
        read_exact_or_err(reader, &mut chdr, "truncated UL chunk header")?;
        let (raw, comp) = (get_u32(&chdr[0..]), get_u32(&chdr[4..]));
        self.rem_in = match (self.rem_in - 8).checked_sub(u64::from(comp)) {
            Some(rem) if raw == 0 || comp > 0 => rem,
            _ => return dec_err("corrupt UL chunk bounds"),
        };
        let Some(rem_out) = self.rem_out.checked_sub(u64::from(raw)) else {
            return dec_err("UL size mismatch");
        };
        self.rem_out = rem_out;
        Ok((raw as usize, comp as usize))
    }

    /// Checks that the chunks read account for the whole file and the whole output.
    fn end(self) -> Result<()> {
        match self {
            Self { rem_in: 0, rem_out: 0 } => Ok(()),
            Self { rem_in: 0, .. } => dec_err("UL size mismatch"),
            _ => dec_err("UL trailing bytes"),
        }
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

/// Streaming UL v7 (`repr_id == 0`) file decompressor.
/// Reads the 20-byte UL header; returns `Ok(None)` if `repr_id != 0` so the caller can
/// fall back to in-memory `decompress_with_limit`. Otherwise streams chunks through a bounded
/// `nw + 2` pipeline with incremental CRC32 and `BufWriter<File>`, verifying final CRC
/// and exact size. Returns `Ok(Some((in_bytes, orig_bytes)))`.
///
/// It takes fewer workers than `threads` when that is what keeps its heap within
/// `max_mem_bytes`. All the chunk headers are read before `out_path` is created.
///
/// # Errors
/// [`Error::InvalidInput`] when a single worker needs more. The message names the size.
pub fn decompress_file_streaming_with_limit(
    in_path: &str,
    out_path: &str,
    threads: usize,
    max_mem_bytes: usize,
) -> Result<Option<(u64, u64)>> {
    let mut created = false;
    let create = || {
        let file = File::create(out_path).map_err(|e| io_err(format_args!("create {out_path}"), e))?;
        created = true;
        Ok(file)
    };
    let done = decompress_file_streaming_into(in_path, create, threads, max_mem_bytes);
    // Nothing of a failed archive stays.
    if done.is_err() && created {
        let _ = std::fs::remove_file(out_path);
    }
    done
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
    const IO_BUFS: usize = 2 << 20; // The reader's and the writer's.
    let nw = crate::worker_count(threads);
    let in_file = File::open(in_path).map_err(|e| io_err(format_args!("open {in_path}"), e))?;
    let in_bytes = in_file
        .metadata()
        .map_err(|e| io_err(format_args!("metadata {in_path}"), e))?
        .len();
    let mut reader = BufReader::with_capacity(1 << 20, in_file);

    let mut hdr = [0u8; UL_HEADER];
    if in_bytes < UL_HEADER as u64 {
        return Err(Error::CorruptStream("not a UL file".into()));
    }
    read_exact_or_err(&mut reader, &mut hdr, "not a UL file")?;
    if hdr[0] != b'U' || hdr[1] != b'L' {
        return Err(Error::CorruptStream("not a UL file".into()));
    }
    let ver = hdr[2];
    if ver != UL_VERSION {
        return Err(Error::Unsupported("unsupported UL version".into()));
    }
    let flags = hdr[3];
    let orig_size = get_u64(&hdr[4..]);
    let expected_crc = get_u32(&hdr[12..]);
    let nchunks = get_u32(&hdr[16..]) as usize;

    // Stored UL archive: stream-copy directly while verifying CRC32.
    if (flags & 1) != 0 {
        if in_bytes - UL_HEADER as u64 != orig_size {
            return Err(Error::CorruptStream("corrupt stored UL".into()));
        }
        crate::check_ceiling(UL_ARCHIVE, IO_BUFS + 256 * 1024, max_mem_bytes)?;
        let mut writer = BufWriter::with_capacity(1 << 20, create()?);
        let mut buf = vec![0u8; 256 * 1024];
        let mut rem = orig_size;
        let mut crc_acc = 0u32;
        while rem > 0 {
            let want = (buf.len() as u64).min(rem) as usize;
            let got = read_chunk_into(&mut reader, &mut buf[..want])?;
            if got == 0 {
                return Err(Error::CorruptStream("corrupt stored UL".into()));
            }
            crc_acc = crc32_update(crc_acc, &buf[..got]);
            writer.write_all(&buf[..got]).map_err(|e| io_err("write output", e))?;
            rem -= got as u64;
        }
        if crc_acc != expected_crc {
            return Err(Error::CorruptStream("UL CRC mismatch".into()));
        }
        writer.flush().map_err(|e| io_err("flush output", e))?;
        return Ok(Some((in_bytes, orig_size)));
    }

    let repr_id = (flags >> 1) & 0x0F;
    if repr_id != 0 {
        return Ok(None);
    }

    if (nchunks as u64) > (in_bytes - UL_HEADER as u64) / 8 {
        return Err(Error::CorruptStream("corrupt UL chunk count".into()));
    }

    // Read every chunk header first: the largest chunk says what a worker needs. A small
    // buffer of its own hops over the bodies.
    let mut walk = ChunkWalk { rem_in: in_bytes - UL_HEADER as u64, rem_out: orig_size };
    let (mut max_raw, mut max_comp) = (0usize, 0usize);
    {
        let mut ahead = walk;
        let mut headers = BufReader::with_capacity(4 << 10, reader.get_ref());
        headers
            .seek(SeekFrom::Start(UL_HEADER as u64))
            .map_err(|e| io_err("seek input", e))?;
        for _ in 0..nchunks {
            let (raw, comp) = ahead.next(&mut headers)?;
            headers.seek_relative(comp as i64).map_err(|e| io_err("seek input", e))?;
            max_raw = max_raw.max(raw);
            max_comp = max_comp.max(comp);
        }
        ahead.end()?;
    }
    reader.seek(SeekFrom::Start(UL_HEADER as u64)).map_err(|e| io_err("seek input", e))?;

    let streams = stream_bytes(grown(max_raw));
    let need = |workers: usize| {
        // Each worker holds a chunk, coded and decoded. Of the `workers + 2` in flight, two
        // more wait on either side.
        let waiting = if workers > 1 { max_raw.max(max_comp).saturating_mul(2) } else { 0 };
        (FIXED_BYTES + streams)
            .saturating_add(max_raw)
            .saturating_add(max_comp)
            .saturating_mul(workers)
            .saturating_add(waiting)
            .saturating_add(IO_BUFS)
    };
    let nw = crate::workers_within(UL_ARCHIVE, nw.min(nchunks), max_mem_bytes, need)?;
    let room = streams + (max_mem_bytes - need(nw)) / nw;
    // The headers are read twice: refuse a file that changed in between.
    let mut next_chunk = |reader: &mut BufReader<File>| match walk.next(reader)? {
        (raw, comp) if raw <= max_raw && comp <= max_comp => Ok((raw, comp)),
        _ => dec_err("corrupt UL chunk bounds"),
    };

    let mut writer = BufWriter::with_capacity(1 << 20, create()?);
    let mut total_written: u64 = 0;
    let mut crc_acc: u32 = 0;

    let res: Result<()> = if nw <= 1 {
        let mut scratch = DecompressScratch::with_room(room);
        let mut comp_buf: Vec<u8> = Vec::new();
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut run = || -> Result<()> {
            comp_buf
                .try_reserve_exact(max_comp)
                .map_err(|_| Error::CorruptStream("UL chunk allocation failed".into()))?;
            raw_buf
                .try_reserve_exact(max_raw)
                .map_err(|_| Error::CorruptStream("UL output allocation failed".into()))?;
            for _ in 0..nchunks {
                let (clen_orig, clen_comp) = next_chunk(&mut reader)?;
                comp_buf.resize(clen_comp, 0);
                read_exact_or_err(&mut reader, &mut comp_buf, "truncated UL chunk body")?;
                raw_buf.clear();
                decompress_chunk(
                    &comp_buf[..clen_comp],
                    &mut raw_buf.spare_capacity_mut()[..clen_orig],
                    &mut scratch,
                )?;
                // SAFETY: `decompress_chunk` initialized all `clen_orig` bytes.
                unsafe {
                    raw_buf.set_len(clen_orig);
                }
                crc_acc = crc32_update(crc_acc, &raw_buf);
                writer
                    .write_all(&raw_buf)
                    .map_err(|e| io_err("write output", e))?;
                total_written += clen_orig as u64;
            }
            Ok(())
        };
        run()
    } else {
        struct DecPipe {
            in_queue: VecDeque<(usize, usize, Vec<u8>)>,
            in_eof: bool,
            out_ready: BTreeMap<usize, Vec<u8>>,
            next_out: usize,
            in_flight: usize,
            aborted: bool,
            first_err: Option<Error>,
        }
        let max_in_flight = nw + 2;
        let pipe = Mutex::new(DecPipe {
            in_queue: VecDeque::with_capacity(max_in_flight),
            in_eof: false,
            out_ready: BTreeMap::new(),
            next_out: 0,
            in_flight: 0,
            aborted: false,
            first_err: None,
        });
        let cv_space = Condvar::new();
        let cv_work = Condvar::new();
        let cv_out = Condvar::new();

        let fail_pipe = |pipe: &Mutex<DecPipe>, e: Error| {
            let mut g = lock_pipe(pipe);
            g.aborted = true;
            if g.first_err.is_none() {
                g.first_err = Some(e);
            }
            cv_space.notify_all();
            cv_work.notify_all();
            cv_out.notify_all();
        };
        let stop = || fail_pipe(&pipe, Error::CorruptStream("a UL decoder thread panicked".into()));

        std::thread::scope(|scope| {
            let _end = crate::EndOnPanic(&stop);
            // Reader thread: reads chunk headers & compressed bodies with bounded nw + 2 permits.
            scope.spawn(|| {
                let _end = crate::EndOnPanic(&stop);
                for idx in 0..nchunks {
                    {
                        let mut g = lock_pipe(&pipe);
                        while g.in_flight >= max_in_flight && !g.aborted {
                            g = wait_pipe(&cv_space, g);
                        }
                        if g.aborted {
                            return;
                        }
                    }
                    let (clen_orig, clen_comp) = match next_chunk(&mut reader) {
                        Ok(sizes) => sizes,
                        Err(e) => {
                            fail_pipe(&pipe, e);
                            return;
                        }
                    };
                    let mut comp = Vec::new();
                    if comp.try_reserve_exact(clen_comp).is_err() {
                        fail_pipe(&pipe, Error::CorruptStream("UL chunk allocation failed".into()));
                        return;
                    }
                    comp.resize(clen_comp, 0);
                    if let Err(e) =
                        read_exact_or_err(&mut reader, &mut comp, "truncated UL chunk body")
                    {
                        fail_pipe(&pipe, e);
                        return;
                    }
                    let mut g = lock_pipe(&pipe);
                    if g.aborted {
                        return;
                    }
                    g.in_queue.push_back((idx, clen_orig, comp));
                    g.in_flight += 1;
                    cv_work.notify_one();
                }
                let mut g = lock_pipe(&pipe);
                g.in_eof = true;
                cv_work.notify_all();
                cv_out.notify_all();
            });

            // Worker threads: decompress chunks independently.
            for _ in 0..nw {
                scope.spawn(|| {
                    let _end = crate::EndOnPanic(&stop);
                    let mut scratch = DecompressScratch::with_room(room);
                    loop {
                        let item = {
                            let mut g = lock_pipe(&pipe);
                            while g.in_queue.is_empty() && !g.in_eof && !g.aborted {
                                g = wait_pipe(&cv_work, g);
                            }
                            if g.aborted {
                                return;
                            }
                            match g.in_queue.pop_front() {
                                Some(it) => it,
                                None => return,
                            }
                        };
                        let (idx, clen_orig, comp) = item;
                        #[cfg(test)]
                        crate::pipeline_tests::hit(in_path, idx);
                        let mut raw = Vec::new();
                        if raw.try_reserve_exact(clen_orig).is_err() {
                            fail_pipe(&pipe, Error::CorruptStream("UL output allocation failed".into()));
                            return;
                        }
                        if let Err(e) = decompress_chunk(
                            &comp,
                            &mut raw.spare_capacity_mut()[..clen_orig],
                            &mut scratch,
                        ) {
                            fail_pipe(&pipe, e);
                            return;
                        }
                        // SAFETY: `decompress_chunk` initialized all `clen_orig` bytes.
                        unsafe {
                            raw.set_len(clen_orig);
                        }
                        drop(comp);
                        let mut g = lock_pipe(&pipe);
                        if g.aborted {
                            return;
                        }
                        g.out_ready.insert(idx, raw);
                        if idx == g.next_out {
                            cv_out.notify_one();
                        }
                    }
                });
            }

            // Main thread: write chunks in strict order, update incremental CRC32.
            for want in 0..nchunks {
                let raw = {
                    let mut g = lock_pipe(&pipe);
                    loop {
                        if g.aborted {
                            break None;
                        }
                        if let Some(v) = g.out_ready.remove(&want) {
                            g.next_out = want + 1;
                            break Some(v);
                        }
                        g = wait_pipe(&cv_out, g);
                    }
                };
                let Some(raw) = raw else {
                    break;
                };
                crc_acc = crc32_update(crc_acc, &raw);
                total_written += raw.len() as u64;
                let wres = writer.write_all(&raw);
                drop(raw);
                if let Err(e) = wres {
                    fail_pipe(&pipe, io_err("write output", e));
                    break;
                }
                let mut g = lock_pipe(&pipe);
                g.in_flight -= 1;
                cv_space.notify_one();
            }
        });

        let st = into_inner_pipe(pipe);
        match st.first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    };

    res?;
    if total_written != orig_size {
        return Err(Error::CorruptStream("UL size mismatch".into()));
    }
    if crc_acc != expected_crc {
        return Err(Error::CorruptStream("UL CRC mismatch".into()));
    }
    writer.flush().map_err(|e| io_err("flush output", e))?;
    Ok(Some((in_bytes, orig_size)))
}

// Memory bound of the budgeted path.
//
// A worker that codes one segment holds the segment, the payload it writes, the match
// tables of its level and the buffers of one block. Each term below is the capacity the
// encoder reserves, or a limit it enforces, so the sum bounds the heap whatever the input.

/// Histograms, context tables, price models, decode tables and bitmaps: none of them
/// grows with the segment.
const FIXED_BYTES: usize = 2 << 20;
/// Smallest block the optimal parser takes to fit a plan. Smaller blocks cost ratio,
/// far less than the fall to a lower level they avoid.
const OPT_MIN_BLOCK: usize = 64 * 1024;
/// Largest block any level codes.
const MAX_BLOCK: usize = 2048 * 1024;

/// Bytes of the match-finder tables for a `len`-byte segment.
#[cfg(test)]
fn match_table_bytes(level: i32, len: usize) -> usize {
    match_table_bytes_with(level, len, false, false)
}

/// `match_table_bytes`, with `full_dense` trees at levels 6, 7 and 9, and what level 5 takes when
/// the plan is `tight`.
fn match_table_bytes_with(level: i32, len: usize, full_dense: bool, tight: bool) -> usize {
    match level {
        ..=1 => 4 << small_hash_bits(len, L1_BITS),
        2 => (4 << small_hash_bits(len, LONG_BITS)) + (4 << small_hash_bits(len, SHORT_BITS)),
        3 => (4 << small_hash_bits(len, LONG_BITS)) + (16 << small_hash_bits(len, SHORT_BITS)),
        4 | 5 => FastOptState::table_bytes(level, len, tight),
        _ => {
            let p = opt_params(level);
            BTMatchFinder::table_bytes_with(len, p.max_win, p.ldm, full_dense)
        }
    }
}

/// Room for a coded segment. A block costs at most 9 bytes more than its input, and it
/// spans an eighth of the smallest block size (8 KiB) or more, unless the segment itself
/// is shorter than a block: then it has nine blocks at most.
const fn coded_room(len: usize) -> usize {
    len + len / 512 + 1024
}

/// Upper bound of what one worker holds while it codes a `len`-byte segment at `level`,
/// with optimal-parser blocks of at most `opt_blk` bytes.
fn encode_bytes(level: i32, len: usize, opt_blk: usize) -> usize {
    encode_bytes_with(level, len, opt_blk, false)
}

/// `encode_bytes`, with `full_dense` trees at levels 6, 7 and 9.
fn encode_bytes_with(level: i32, len: usize, opt_blk: usize, full_dense: bool) -> usize {
    let block = match level {
        ..=3 => fast_block::Encoder::bytes(fast_block::MAX_BLOCK.min(len)),
        4 | 5 => FastOptState::block_bytes(fast_block::MAX_BLOCK.min(len)),
        _ => opt_block_bytes(opt_blk.min(len)),
    };
    // Levels 5..=9 filter x86 code in a copy of the segment.
    let filtered = if level >= 5 && len >= 32768 { len } else { 0 };
    let tables = match_table_bytes_with(level, len, full_dense, opt_blk < fast_block::MAX_BLOCK);
    [coded_room(len), filtered, tables, block, FIXED_BYTES]
        .into_iter()
        .fold(len, usize::saturating_add)
}

/// What decoding a `len`-byte segment holds besides the stream buffers of its blocks:
/// the payload, the output and the decode tables.
const fn decode_floor(len: usize) -> usize {
    len.saturating_mul(2).saturating_add(FIXED_BYTES)
}

/// Bound of the stream buffers a worker keeps over the blocks of a `len`-byte segment. See
/// [`decode_worker_bytes`].
fn stream_bytes(len: usize) -> usize {
    5 * MAX_BLOCK.min(len) + 1024
}

/// A transform may add a header or a few escapes to a segment: 6 to 611 bytes on the
/// test corpora (0.4 % of a 256 KiB segment at most), while text shrinks by a third.
/// A segment that grows past this margin is coded with smaller blocks or a lower level.
const fn grown(segment_bytes: usize) -> usize {
    segment_bytes.saturating_add(segment_bytes / 64 + (64 << 10))
}

/// Smallest budget whose `MemoryPlan` admits a `len`-byte segment: the plan keeps a
/// sixteenth for I/O and grants a segment half of the rest.
const fn plan_floor(len: usize) -> usize {
    len.saturating_mul(2).saturating_add(len / 7 + (1 << 20))
}

/// Budget with which a Turbo worker codes segments of `segment_bytes` at `level`, or at
/// any lower level, with full-size blocks.
pub fn encode_worker_bytes(level: i32, segment_bytes: usize) -> usize {
    encode_worker_bytes_with(level, segment_bytes, false)
}

fn encode_worker_bytes_with(level: i32, segment_bytes: usize, full_dense: bool) -> usize {
    let len = grown(segment_bytes);
    (1..=level.clamp(1, 9))
        .map(|l| encode_bytes_with(l, len, opt_params(l).blk_sz, full_dense))
        .fold(plan_floor(len), usize::max)
}

/// Workers the memory-plan rule below counts on, whatever the thread count: the plan must
/// not depend on `threads`, so that every thread count codes the same archive.
const DENSE_WORKER_CAP: usize = 16;

/// Turbo plan budget for `level` and `segment_bytes` under `max_mem_bytes`. Levels 6, 7 and 9
/// get the budget of one dense tree over their window when it keeps as many workers (up to
/// `DENSE_WORKER_CAP`) as the tiered finder: smaller and faster archives for more memory.
pub fn turbo_worker_budget(level: i32, segment_bytes: usize, max_mem_bytes: usize) -> usize {
    let tiered = encode_worker_bytes(level, segment_bytes);
    if !matches!(level, 6 | 7 | 9) {
        return tiered;
    }
    let dense = encode_worker_bytes_with(level, segment_bytes, true);
    let workers = |need: usize| (max_mem_bytes / need.max(1)).min(DENSE_WORKER_CAP);
    if dense > tiered && workers(dense) >= workers(tiered) && workers(dense) > 0 {
        dense
    } else {
        tiered
    }
}

/// Budget with which a Turbo worker decodes a `transformed_len`-byte segment of an archive
/// cut every `segment_bytes`, whatever its level.
///
/// The stream buffers keep their largest size over the blocks of a segment: the literals
/// and the tokens (one block each at most), four offset-slot buffers that may each peak
/// in a different block (half a block each, a new offset spanning two bytes or more),
/// align4 (half a block) and the two length-slot buffers (a quarter and an eighth).
/// That is under 4.9 blocks; a stream that needs more is refused, not allocated.
///
/// The budget is also a plan that admits the segment: `MemoryPlan` keeps a sixteenth for
/// I/O and grants a segment half of the rest, so twice the segment plus the block buffers
/// fell short for segments cut past about 119 MiB: a 256 MiB segment the encoder had
/// admitted was refused at decode.
pub fn decode_worker_bytes(segment_bytes: usize, transformed_len: usize) -> usize {
    let len = grown(segment_bytes).max(transformed_len);
    decode_floor(len)
        .saturating_add(stream_bytes(len))
        .max(plan_floor(len))
}

/// Budgeted Turbo codec for one transformed segment.
pub struct ClCodec;

impl ClCodec {
    /// Decodes only the first `prefix_len` bytes of a chunk made by this codec
    /// ([`crate::traits::Block::encode`] or `encode_into`), and stops there: blocks past the
    /// one that holds the prefix are not decoded, and in that block each stream is decoded
    /// only as far as the prefix needs it (mode 2 has blocks of 128 KiB at most, which
    /// are decoded whole). The result equals `&decode(src, len, level)?[..prefix_len]`.
    ///
    /// When the chunk used the x86 filter, decoding runs to the end of the 256 KiB filter
    /// segment that holds the last prefix byte. All the block headers are checked, but the
    /// coded data past what is decoded is not read: a chunk damaged there still yields its
    /// prefix.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] when `prefix_len` exceeds the decoded length of the chunk, and
    /// [`Error::CorruptStream`] when a header or a stream the prefix needs is malformed or
    /// truncated.
    pub fn decompress_chunk_prefix(src: &[u8], prefix_len: usize) -> Result<Vec<u8>> {
        decode_chunk_prefix(src, prefix_len, DecompressScratch::new())
    }
}

impl crate::traits::Block for ClCodec {
    const TIER: uz_kernels::Tier = uz_kernels::Tier::Turbo;
    const MAX_LEVEL: i32 = 9;
    fn fits(plan: &uz_kernels::MemoryPlan, len: usize, level: i32) -> bool {
        let smallest = opt_params(level).blk_sz.min(OPT_MIN_BLOCK);
        encode_bytes(level, len, smallest) <= plan.budget.max_bytes
    }
    // Every level shares one decoder, which needs far less than any encoder. The stream
    // buffers are charged block by block in `decode_with_plan`.
    fn decode_fits(plan: &uz_kernels::MemoryPlan, len: usize, _: i32) -> bool {
        decode_floor(len) <= plan.budget.max_bytes
    }
    fn encode(data: &[u8], level: i32) -> Vec<u8> {
        let mut out = Vec::new();
        compress_chunk_dispatch(
            data,
            level,
            false,
            &mut out,
            &mut WorkerEncState::for_level(level),
            &mut Vec::new(),
        );
        out
    }
    fn encode_into(data: &[u8], level: i32, plan: &uz_kernels::MemoryPlan, out: &mut Vec<u8>) {
        Self::encode_into_mt(data, level, plan, &SpareThreads::new(0), out);
    }
    fn encode_into_mt(
        data: &[u8],
        level: i32,
        plan: &uz_kernels::MemoryPlan,
        spare: &SpareThreads,
        out: &mut Vec<u8>,
    ) {
        Self::encode_into_reusing(data, level, plan, spare, out, &mut ClEncodeScratch::default());
    }
    fn decode(data: &[u8], len: usize, _: i32) -> Result<Vec<u8>> {
        decode_chunk(data, len, DecompressScratch::new())
    }
    fn decode_with_plan(
        data: &[u8],
        len: usize,
        _: i32,
        plan: &uz_kernels::MemoryPlan,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut scratch = ClDecodeScratch::new();
        Self::decode_with_plan_into(data, len, plan, &mut out, &mut scratch)?;
        Ok(out)
    }
}

impl ClCodec {
    /// `encode_into_mt` with the tables and buffers of `scratch`.
    pub(crate) fn encode_into_reusing(
        data: &[u8],
        level: i32,
        plan: &uz_kernels::MemoryPlan,
        spare: &SpareThreads,
        out: &mut Vec<u8>,
        scratch: &mut ClEncodeScratch,
    ) {
        use uz_kernels::StreamKind;
        // `fits` accepted the smallest block: take the largest one the plan allows.
        let mut opt_blk = opt_params(level).blk_sz;
        while opt_blk > OPT_MIN_BLOCK && encode_bytes(level, data.len(), opt_blk) > plan.budget.max_bytes
        {
            opt_blk /= 2;
        }
        let opts = ChunkOpts {
            level,
            allow_replay: false,
            // The container already filtered a segment it classified as code.
            bcj: plan.stream_kind != StreamKind::ExecCode,
            opt_blk,
        };
        out.reserve_exact(coded_room(data.len()));
        let ClEncodeScratch { state, bcj_tmp } = scratch;
        if state.as_ref().is_some_and(|(l, _)| *l != level) {
            *state = None;
        }
        let (_, state) = state.get_or_insert_with(|| (level, WorkerEncState::for_level(level)));
        if let WorkerEncState::Opt(st) = state {
            // A function of the plan alone, like the block size: every thread count agrees.
            st.full_dense = encode_bytes_with(level, data.len(), opt_blk, true) <= plan.budget.max_bytes;
        }
        compress_chunk_with_spare(data, opts, Some(spare), out, state, bcj_tmp);
    }

    /// [`ClCodec::decode_with_plan_into`] straight into the memory of the caller. On an error `out`
    /// holds part of the segment.
    pub(crate) fn decode_with_plan_to_slice(
        data: &[u8],
        plan: &uz_kernels::MemoryPlan,
        out: &mut [u8],
        scratch: &mut ClDecodeScratch,
    ) -> Result<u32> {
        scratch.0.reset_room(plan.budget.max_bytes.saturating_sub(decode_floor(out.len())));
        // SAFETY: same length and layout, and the borrow lasts as long. The chunk decoder only
        // writes bytes it has decoded, so `out` stays initialized whether it succeeds or not.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), out.len())
        };
        decompress_chunk_crc(data, dst, &mut scratch.0)
    }

    /// [`Block::decode_with_plan`] writing into `out` and reusing per-worker stream buffers.
    pub(crate) fn decode_with_plan_into(
        data: &[u8],
        len: usize,
        plan: &uz_kernels::MemoryPlan,
        out: &mut Vec<u8>,
        scratch: &mut ClDecodeScratch,
    ) -> Result<u32> {
        let max_room = plan.budget.max_bytes.saturating_sub(decode_floor(len));
        scratch.0.reset_room(max_room);
        out.clear();
        if out.capacity() < len {
            out.try_reserve_exact(len)
                .map_err(|_| Error::CorruptStream("UL output allocation failed".into()))?;
        }
        let crc = decompress_chunk_crc(data, &mut out.spare_capacity_mut()[..len], &mut scratch.0)?;
        // SAFETY: successful chunk decoding initialized the entire destination.
        unsafe { out.set_len(len) };
        Ok(crc)
    }
}

fn decode_chunk(data: &[u8], len: usize, mut scratch: DecompressScratch) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(len);
    decompress_chunk(data, &mut out.spare_capacity_mut()[..len], &mut scratch)?;
    // SAFETY: successful chunk decoding initialized the entire destination.
    unsafe { out.set_len(len) };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic bytes drawn from the `symbols` lowest values (0 for all 256).
    pub(super) fn noise(len: usize, mut seed: u64, symbols: u32) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = (seed >> 24) as u32;
                (if symbols == 0 { v } else { u32::from(b'a') + v % symbols }) as u8
            })
            .collect()
    }

    /// Words drawn from a small dictionary: short matches at short distances.
    pub(super) fn words(len: usize, seed: u64) -> Vec<u8> {
        let dict = noise(4096 + 16, seed, 26);
        let picks = noise(len / 2 + 16, !seed, 0);
        let mut out = Vec::with_capacity(len + 16);
        for pick in picks.chunks_exact(2) {
            if out.len() >= len {
                break;
            }
            let start = usize::from(pick[0]) * 16;
            out.extend_from_slice(&dict[start..start + 3 + usize::from(pick[1] % 8)]);
            out.push(b' ');
        }
        out.truncate(len);
        out
    }

    /// Lengths of the blocks of one coded chunk.
    fn block_lens(chunk: &[u8]) -> Vec<usize> {
        let mut p = 1;
        if chunk[0] & 1 != 0 {
            p += 4 + (get_u32(&chunk[1..]) as usize).div_ceil(8);
        }
        let mut lens = Vec::new();
        while p < chunk.len() {
            let len = get_u32(&chunk[p..]) as usize;
            let coded = chunk[p + 4] != 0;
            p += 5 + if coded { 4 + get_u32(&chunk[p + 5..]) as usize } else { len };
            lens.push(len);
        }
        lens
    }

    /// Byte offset inside a coded block where the literal stream starts.
    fn lit_payload_offset(blk: &[u8]) -> usize {
        let has_align4 = (blk[0] & 8) != 0;
        let mut bp = 1usize;
        let _n_lits = get_varint_u32(blk, &mut bp).expect("n_lits varint");
        let n_seqs = get_varint_u32(blk, &mut bp).expect("n_seqs varint");
        if n_seqs > 0 {
            let extra_fields = 8 + usize::from(has_align4);
            for _ in 0..extra_fields {
                let _ = get_varint_u32(blk, &mut bp).expect("seq header varint");
            }
        }
        bp
    }

    pub(super) fn chunk(src: &[u8], level: i32, state: &mut WorkerEncState) -> Vec<u8> {
        let mut out = Vec::new();
        compress_chunk_dispatch(src, level, false, &mut out, state, &mut Vec::new());
        out
    }

    #[test]
    fn level_4_slides_past_its_position_field() {
        use crate::traits::Block;
        // Level 4 keeps 24 bits of a position. A zero run as long as that leaves the entries of
        // the random prefix in the tables, where they alias to other distances. The text that
        // follows lies wholly past the wrap and must still find its matches.
        let prefix = noise(64 << 10, 7, 0);
        let text = words(1 << 20, 11);
        let mut src = prefix.clone();
        src.resize(src.len() + (1 << 24), 0);
        src.extend_from_slice(&prefix);
        let cut = src.len();
        src.extend_from_slice(&text);

        let enc = ClCodec::encode(&src, 4);
        assert_eq!(ClCodec::decode(&enc, src.len(), 4).unwrap(), src);
        let apart = ClCodec::encode(&src[..cut], 4).len() + ClCodec::encode(&text, 4).len();
        assert!(enc.len() <= apart + src.len() / 100, "{} > {apart}", enc.len());
    }

    #[test]
    fn levels_1_to_3_forget_every_position_at_their_reach() {
        use crate::traits::Block;
        const REACH: usize = 2 * FAST_BLOCK_SIZE;
        let coded = |src: &[u8], level: i32, reach: usize| {
            let st = FastWorkerState { reach, ..FastWorkerState::new() };
            let enc = chunk(src, level, &mut WorkerEncState::Fast(st));
            assert!(ClCodec::decode(&enc, src.len(), level).unwrap() == src, "level {level}, reach {reach}");
            enc.len()
        };
        // Bytes that only match their copy, half a reach behind and then a reach behind.
        let (a, b) = (noise(REACH / 2, 1, 0), noise(REACH / 2, 2, 0));
        let near = [&a[..], &a, &b, &b].concat();
        let far = [&a[..], &b, &a, &b].concat();
        // Text and runs go on over three starts of the tables.
        let mut text = words(3 * REACH + 1000, 3);
        text[REACH - 50_000..REACH + 50_000].fill(b' ');
        for level in 1..=3 {
            for src in [&near, &far] {
                assert!(coded(src, level, FAST_REACH) < src.len() * 6 / 10, "level {level}");
            }
            assert!(coded(&near, level, REACH) < near.len() * 6 / 10, "level {level}");
            assert!(coded(&far, level, REACH) >= far.len(), "level {level}");
            let (whole, cut) = (coded(&text, level, FAST_REACH), coded(&text, level, REACH));
            assert!(cut != whole && cut < whole + whole / 20, "level {level}: {whole}, {cut}");
        }
    }

    #[test]
    fn level_1_finds_what_a_match_covered() {
        use crate::traits::Block;
        // Records that take more positions than the table has, each time from another of their
        // first bytes on. A match is not searched byte by byte, but it leaves its third position,
        // which keeps its bytes in the table for the next time.
        const LEN: usize = 64;
        let records = noise(2048 * LEN, 5, 0);
        let mut src = Vec::new();
        for pick in noise(3 * 40_000, 6, 0).as_chunks::<3>().0 {
            let start = LEN * (usize::from(u16::from_le_bytes([pick[0], pick[1]])) % 2048);
            src.extend_from_slice(&records[start + usize::from(pick[2] % 8)..start + LEN]);
        }
        let enc = ClCodec::encode(&src, 1);
        assert_eq!(ClCodec::decode(&enc, src.len(), 1).unwrap(), src);
        // Without that position: 307,592 bytes of 2,420,181.
        assert!(enc.len() < src.len() / 8, "{} of {}", enc.len(), src.len());
    }

    #[test]
    fn a_used_state_codes_as_a_new_one() {
        // The state of a thread goes from chunk to chunk, and the bytes must not tell which
        // chunks it coded before. These share their text, so an old position would match.
        let text = words(600_000, 1);
        let sizes = [600_000, 3_000, 300_000, 0, 40_000, 600_000, 140_000, 17];
        for level in 1..=4 {
            let mut used = WorkerEncState::for_level(level);
            for (i, size) in sizes.into_iter().enumerate() {
                let src = &text[..size];
                let new = chunk(src, level, &mut WorkerEncState::for_level(level));
                assert!(chunk(src, level, &mut used) == new, "level {level}, chunk {i}");
            }
        }
    }

    #[test]
    fn level_five_fast_blocks_reject_damaged_payloads() {
        use crate::traits::Block;
        // A long match, a block crossing, and a tail shorter than a sink's wide copy.
        let mut src = words(70_000, 42);
        src.resize(fast_block::MAX_BLOCK, b'a');
        src.extend_from_within(..);
        src.extend_from_slice(b"trailing bytes");
        let mut enc = ClCodec::encode(&src, 5);
        assert_eq!(enc[0], 0);
        assert_eq!(enc[5], fast_block::MODE);
        assert!(block_lens(&enc).iter().all(|&n| n <= fast_block::MAX_BLOCK));
        assert_eq!(ClCodec::decode(&enc, src.len(), 5).unwrap(), src);
        for n in [1, 16, fast_block::MAX_BLOCK - 1, fast_block::MAX_BLOCK + 1] {
            assert_eq!(ClCodec::decompress_chunk_prefix(&enc, n).unwrap(), src[..n]);
        }
        let end = 10 + get_u32(&enc[6..]) as usize;
        for cut in [5, 9, 10, end - 1, enc.len() - 1] {
            assert!(ClCodec::decode(&enc[..cut], src.len(), 5).is_err());
        }
        // Damage anywhere is an error or other bytes, never a panic or more of them.
        for at in (0..enc.len()).step_by(enc.len() / 400) {
            let mut bad = enc.clone();
            bad[at] ^= 1 << (at % 8);
            if let Ok(out) = ClCodec::decode(&bad, src.len(), 5) {
                assert_eq!(out.len(), src.len());
            }
        }
        enc[10] |= 0x80; // Reserved flags in the first fast block.
        assert!(ClCodec::decode(&enc, src.len(), 5).is_err());
    }

    #[test]
    fn block_buffers_stay_within_their_limits() {
        // `encode_bytes` charges the capacities that `reserve` sets: no buffer may grow
        // while a chunk is coded, and the payload must fit the room reserved for it.
        fn held(seqs: &Vec<Seq>, bb: &BlockBuffers) -> usize {
            let bytes = [
                &bb.lits, &bb.lits_sub, &bb.lit_prev, &bb.lit_pos4, &bb.lit_ctx,
                &bb.tokens, &bb.align4, &bb.extra_ll, &bb.extra_ml, &bb.extra_bits.buf, &bb.encoded,
                &bb.lit_enc[0], &bb.lit_enc[1],
            ];
            seqs.capacity() * core::mem::size_of::<Seq>()
                + bytes.iter().map(|v| v.capacity()).sum::<usize>()
                + bb.off_slots.iter().map(Vec::capacity).sum::<usize>()
                + 2 * bb.rans_scratch.capacity()
        }
        let inputs = [
            noise(300_000, 1, 0),
            vec![0; 300_000],
            noise(300_000, 2, 2),
            noise(300_000, 3, 4),
            noise(300_000, 4, 16),
            words(300_000, 5),
        ];
        for (i, src) in inputs.iter().enumerate() {
            for level in [1, 2, 3, 4, 5, 9] {
                // The optimal parser is slow without optimization: half the input will do.
                let src = if level >= 6 { &src[..src.len() / 2] } else { &src[..] };
                let mut state = WorkerEncState::for_level(level);
                let out = chunk(src, level, &mut state);
                assert!(out.len() <= coded_room(src.len()), "input {i}, level {level}");
                let (held, limit) = match &state {
                    WorkerEncState::Fast(st) => {
                        let (own, bb) = st.coder.held();
                        (own + held(&Vec::new(), bb), fast_block::Encoder::bytes(fast_block::MAX_BLOCK.min(src.len())))
                    }
                    WorkerEncState::FastOpt(st) => {
                        let (own, bb) = st.coder.held();
                        let limit = FastOptState::block_bytes(fast_block::MAX_BLOCK.min(src.len()));
                        (FastOptState::FIXED_BYTES + own + held(&Vec::new(), bb), limit)
                    }
                    WorkerEncState::Opt(st) => {
                        let dp = (st.m_start.capacity() + st.dp_price.capacity()) * 4
                            + st.dp.capacity() * core::mem::size_of::<OptNode>();
                        let matches = st.blk_matches.capacity() * core::mem::size_of::<u32>();
                        let max_blk = opt_params(level).blk_sz.min(src.len());
                        (held(&st.seqs, &st.bb) + dp + matches, opt_block_bytes(max_blk))
                    }
                };
                assert!(held <= limit, "input {i}, level {level}: {held} > {limit}");
            }
        }
    }

    #[cfg(feature = "multi-thread")]
    #[test]
    fn finder_parser_pipeline_matches_sequential_exact() {
        let mut src = words(600_000, 42);
        src.extend_from_slice(&noise(400_000, 99, 16));
        src.extend_from_slice(&vec![b'a'; 300_000]);
        for level in [6, 7, 8, 9] {
            let blk_sz = if level == 9 { 256 * 1024 } else { opt_params(level).blk_sz };
            let mut seq_out = Vec::new();
            let mut seq_st = WorkerEncState::for_level(level);
            let opts = ChunkOpts {
                level,
                allow_replay: false,
                bcj: false,
                opt_blk: blk_sz,
            };
            compress_chunk_with_spare(&src, opts, None, &mut seq_out, &mut seq_st, &mut Vec::new());

            let spare = SpareThreads::with_mem_slack(4, 128 << 20);
            let _busy = spare.enter();
            let mut par_out = Vec::new();
            let mut par_st = WorkerEncState::for_level(level);
            compress_chunk_with_spare(
                &src,
                opts,
                Some(&spare),
                &mut par_out,
                &mut par_st,
                &mut Vec::new(),
            );
            assert!(spare.helpers_started() > 0, "level {level}: pipeline helper did not start");
            assert_eq!(seq_out, par_out, "level {level}: pipelined bytes differ from sequential");
        }
    }

    #[test]
    fn match_words_preserve_extremes_and_longest_candidate() {
        let mut words = Vec::new();
        for dist in [1, 1 << 26, 1 << 27] {
            for len in [2, 3, 32, 33, 273, 1 << 21] {
                words.clear();
                append_matches(&mut words, &[Match { dist, len }]);
                assert_eq!(words.len(), 1 + usize::from(len > 32));
                let mut it = words.iter();
                let m = unpack_match(*it.next().unwrap(), &mut it);
                assert_eq!((m.dist, m.len), (dist, len));
                assert!(it.next().is_none());
            }
        }
        let matches: Vec<_> = (1..=64).map(|dist| Match { dist, len: dist + 20 }).collect();
        words.clear();
        append_matches(&mut words, &matches);
        assert!(words.len() <= OPT_WORDS_PER_CALL);
        let mut it = words.iter();
        let mut last = 0;
        while let Some(&word) = it.next() {
            let m = unpack_match(word, &mut it);
            assert!(m.dist == last + 1 || m.dist == 64);
            assert_eq!(m.len, m.dist + 20);
            last = m.dist;
        }
        assert_eq!(last, 64);
    }

    #[test]
    fn a_full_match_buffer_ends_the_block() {
        // Two symbols give the finder a match at every length, far more per position
        // than the buffer holds for a whole block: the block must end early, and whole.
        let src = noise(120_000, 9, 2);
        // The shallow level-5 tree skips most of these matches.
        for level in [6, 9] {
            let out = chunk(&src, level, &mut WorkerEncState::for_level(level));
            let lens = block_lens(&out);
            let max_blk = opt_params(level).blk_sz.min(src.len());
            assert!(lens.len() > 1, "level {level}: the input should fill the match buffer");
            assert!(lens[..lens.len() - 1].iter().all(|&l| l >= max_blk / 8), "level {level}: {lens:?}");
            assert_eq!(lens.iter().sum::<usize>(), src.len());
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&out, &mut dec, &mut DecompressScratch::new()).unwrap();
            // SAFETY: every element was written as an initialized `u8`.
            assert!(dec.iter().zip(&src).all(|(d, s)| unsafe { d.assume_init() } == *s));
        }
    }

    #[test]
    fn skewed_noise_codes_near_its_entropy() {
        use crate::traits::Block;
        // Independent bytes from a skewed distribution, as prediction residuals are: every
        // match is a coincidence that costs more than the literals it covers. The parsers
        // took them all the same, up to 48 % above the entropy of the bytes at level 1 and
        // 17 % at level 6.
        type Source = (&'static str, &'static [i32], fn(u64) -> u8);
        let gens: [Source; 4] = [
            ("geometric", &[1, 2, 3, 4, 6, 9], |r| ((r >> 16) as u32 | 0x8000).trailing_zeros() as u8),
            ("smaller of two nibbles", &[1, 2, 3, 4, 6, 9], |r| {
                ((r >> 20) as u8 & 15).min((r >> 40) as u8 & 15)
            }),
            // Between the matches, more literals are left here than elsewhere.
            ("half zeros", &[1, 2, 3], |r| if (r >> 16) & 1 == 0 { 0 } else { (r >> 40) as u8 }),
            ("mostly zeros", &[1, 2, 3], |r| if (r >> 16) & 3 != 0 { 0 } else { (r >> 40) as u8 }),
        ];
        for (name, levels, byte) in gens {
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let src: Vec<u8> = (0..300_000)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    byte(seed)
                })
                .collect();
            let mut counts = [0usize; 256];
            for &b in &src {
                counts[usize::from(b)] += 1;
            }
            let n = src.len() as f64;
            let bits: f64 =
                counts.iter().filter(|&&c| c != 0).map(|&c| c as f64 * (n / c as f64).log2()).sum();
            for &level in levels {
                let enc = ClCodec::encode(&src, level);
                assert_eq!(ClCodec::decode(&enc, src.len(), level).unwrap(), src, "{name}, level {level}");
                let ratio = enc.len() as f64 / (bits / 8.0);
                assert!(ratio < 1.01, "{name}, level {level}: {ratio:.4} times the entropy");
            }
        }
        // A slow drift from one distribution to its mirror image leaves the block splitter
        // of levels 8 and 9 no boundary to find. The pieces of a large block follow the
        // drift as the 256 KiB blocks of level 6 do.
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let drift: Vec<u8> = (0..600_000u64)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let g = ((seed >> 16) as u32 | 0x8000).trailing_zeros() as u8;
                if (seed >> 40) % 600_000 < i { 15 - g } else { g }
            })
            .collect();
        let sizes = [6, 9].map(|level| {
            let enc = ClCodec::encode(&drift, level);
            assert_eq!(ClCodec::decode(&enc, drift.len(), level).unwrap(), drift, "level {level}");
            enc.len()
        });
        assert!(sizes[1] <= sizes[0] + sizes[0] / 100, "level 6 and 9: {sizes:?}");
    }

    #[test]
    fn fast_levels_round_trip_short_inputs_and_block_ends() {
        use crate::traits::Block;
        // Blocks with matches, without any use for them, and of few symbols.
        let mut src = words(FAST_BLOCK_SIZE, 3);
        src.extend(noise(FAST_BLOCK_SIZE, 4, 0));
        src.extend(noise(FAST_BLOCK_SIZE, 5, 4));
        src.resize(src.len() + 1000, 7);
        let ends = (1..=6).map(|blocks| blocks * fast_block::MAX_BLOCK);
        let lens = (0..70).chain(ends.flat_map(|end| [end - 1, end, end + 1, end + 40]));
        let check = |src: &[u8]| {
            for level in 1..=4 {
                let enc = ClCodec::encode(src, level);
                let dec = ClCodec::decode(&enc, src.len(), level).unwrap();
                assert!(dec == src, "level {level}, {} bytes", src.len());
            }
        };
        for len in lens {
            check(&src[..len]);
        }
        // Short noise, and short runs of one byte.
        for len in 0..70 {
            check(&src[FAST_BLOCK_SIZE..][..len]);
            check(&src[src.len() - len..]);
        }
    }

    #[test]
    fn fast_levels_round_trip_the_ends_of_a_chunk() {
        for level in 1..=4 {
            // Text, noise and a run that crosses the end of the first chunk.
            let len = chunk_size_for_level(level);
            let mut src = words(len / 2, 6);
            src.extend(noise(len / 4, 7, 0));
            src.resize(len + 100, 0);
            for n in [len - 1, len, len + 1, len + 100] {
                let enc = compress(&src[..n], level, 1);
                assert!(decompress(&enc, 1).unwrap() == src[..n], "level {level}, {n} bytes");
                assert!(n <= len || compress(&src[..n], level, 2) == enc, "level {level}, {n} bytes");
            }
        }
    }

    #[test]
    fn fast_levels_round_trip_any_mix_of_copies() {
        use crate::traits::Block;
        // Fresh bytes, runs, and copies of all lengths from any distance, each of them cut short
        // by the next one. Few symbols make matches that nobody planned.
        for case in 0..600u64 {
            let mut dice = noise(40_000, 77 + case, 0).into_iter().map(usize::from);
            let mut roll = |n: usize| (dice.next().unwrap() << 8 | dice.next().unwrap()) % n;
            let symbols = [0, 2, 3, 20][roll(4)];
            let len = if case % 100 == 0 { FAST_BLOCK_SIZE + 5_000 } else { 1 + roll(6_000) };
            let longest = [6, 20, 90, 3_000][roll(4)];
            let fresh = noise(len + longest, !case, symbols);
            let mut src = fresh[..1 + roll(30)].to_vec();
            while src.len() < len {
                // The dice are few: a long input takes its last pieces at once.
                if len > 10_000 && src.len() > 9_000 {
                    src.extend_from_within(..src.len().min(len - src.len()));
                    continue;
                }
                let n = 1 + roll(longest);
                match roll(5) {
                    0 => src.extend_from_slice(&fresh[src.len()..][..n]),
                    1 => src.resize(src.len() + n, fresh[src.len()]),
                    near => {
                        let dist = 1 + roll(if near == 2 { src.len() } else { src.len().min(64) });
                        for _ in 0..n {
                            src.push(src[src.len() - dist]);
                        }
                    }
                }
            }
            src.truncate(len);
            for level in 1..=4 {
                let enc = ClCodec::encode(&src, level);
                assert!(ClCodec::decode(&enc, len, level).unwrap() == src, "case {case}, level {level}");
            }
        }
    }

    #[test]
    fn fast_levels_do_not_depend_on_what_follows_a_chunk() {
        // Long pieces of one text with a few loose letters between them. Several matches reach
        // the end, which cuts the last piece. Behind it the piece goes on, or something else does.
        let book = noise(512, 1, 4);
        for case in 1..=500 {
            let mut dice = noise(1_000, case, 0).into_iter().map(usize::from);
            let mut text = Vec::new();
            while text.len() < 4_000 {
                let mut piece = |len: usize| {
                    let from = dice.next().unwrap() * 2 % (book.len() - 80);
                    text.extend_from_slice(&book[from..][..len + dice.next().unwrap() % len]);
                };
                piece(2);
                piece(40);
            }
            let len = text.len() - 1 - dice.next().unwrap() % 16;
            let other = [&text[..len], &[0; 16]].concat();
            for level in 1..=4 {
                let [a, b] = [&text, &other]
                    .map(|buf| chunk(&buf[..len], level, &mut WorkerEncState::for_level(level)));
                assert!(a == b, "level {level}, case {case}");
            }
        }
    }

    #[test]
    fn a_block_of_mode_1_without_its_matches_leaves_the_repeated_offsets_alone() {
        use crate::traits::Block;
        // Lines of four letters, as in DNA: 2.05 bits each, where a prefix code takes 2.25. Matches
        // do not pay in the first block, so that the decoder does not see the offsets the parse
        // went through. The next block starts with more of these lines, which one of these offsets
        // fits now and then.
        for seed in 1..=12 {
            let mut src = noise(fast_block::MAX_BLOCK + 3_000, seed, 4);
            src.iter_mut().skip(60).step_by(61).for_each(|b| *b = b'\n');
            src.extend(words(20_000, seed));
            for level in 1..=4 {
                let enc = chunk(&src, level, &mut WorkerEncState::for_level(level));
                // Flags of the chunk, length, mode and size of the block, its flags, its literals.
                let mut at = 11;
                assert_eq!(get_varint_u32(&enc, &mut at), Some(fast_block::MAX_BLOCK as u32));
                assert_eq!(get_varint_u32(&enc, &mut at), Some(0), "level {level}: sequences");
                let next = 10 + get_u32(&enc[6..]) as usize;
                assert_eq!([enc[5], enc[next + 4]], [1, fast_block::MODE], "level {level}: modes");
                let dec = ClCodec::decode(&enc, src.len(), level).unwrap();
                assert!(dec == src, "level {level}, seed {seed}");
            }
        }
    }

    #[test]
    fn a_stored_block_leaves_the_repeated_offsets_alone() {
        use crate::traits::Block;
        // The one copy of the first block saves too little to code it. The next block starts with
        // a copy from as far, which is new to the decoder.
        const DIST: usize = 1_000;
        let mut src = noise(DIST, 1, 0);
        src.extend_from_within(..200);
        src.extend(noise(fast_block::MAX_BLOCK + 10 - src.len(), 2, 0));
        src.extend_from_within(src.len() - DIST..src.len() - DIST + 100);
        src.extend(words(50_000, 3));
        for level in 1..=4 {
            let enc = chunk(&src, level, &mut WorkerEncState::for_level(level));
            let modes = [enc[5], enc[5 + fast_block::MAX_BLOCK + 5]];
            assert_eq!(modes, [0, fast_block::MODE], "level {level}: one block stored, one coded");
            assert!(ClCodec::decode(&enc, src.len(), level).unwrap() == src, "level {level}");
        }
    }

    #[test]
    fn match_lengths_count_the_equal_bytes() {
        // Two copies of 80 bytes that differ in one, before or after the middle.
        const MID: usize = 40;
        let one = noise(2 * MID, 5, 0);
        for differs in 0..2 * MID {
            let mut two = one.clone();
            two[differs] ^= 0x10;
            let (a, b) = (one[MID..].as_ptr(), two[MID..].as_ptr());
            let ahead = if differs < MID { MID } else { differs - MID };
            let behind = if differs < MID { MID - 1 - differs } else { MID };
            // SAFETY: `MID` bytes lie on both sides of `a` and `b`.
            unsafe {
                assert_eq!(same16(a, b), ahead.min(16), "{differs}");
                for left in 16..=MID {
                    assert_eq!(match_len16(a, b, b.add(left)), ahead.min(left), "{differs}, {left}");
                }
                for room in 0..=MID {
                    for max in 0..=MID {
                        let want = behind.min(max).min(room);
                        assert_eq!(match_len_back(a, b, max, room), want, "{differs}, {max}, {room}");
                    }
                }
            }
        }
    }

    #[test]
    fn literals_take_the_class_of_the_previous_byte_as_context() {
        use crate::traits::Block;
        // Each byte holds a class in its three high bits and a value in the others. The
        // class of a byte allows two classes for the next one and skews its value, so the
        // bytes are near uniform overall (7.9 bits) and far from it after their predecessor
        // (about 5.5 bits). At that entropy no match pays.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut class = 0u8;
        let src: Vec<u8> = (0..300_000)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let value = ((seed >> 20) as u8 & 31).min((seed >> 40) as u8 & 31);
                let next = (class * 3 + 1 + ((seed >> 60) as u8 & 1)) & 7;
                let byte = (next << 5) | ((value + 7 * class) & 31);
                class = next;
                byte
            })
            .collect();
        let mut counts = [0usize; 256];
        for &b in &src {
            counts[usize::from(b)] += 1;
        }
        let n = src.len() as f64;
        let order0: f64 =
            counts.iter().filter(|&&c| c != 0).map(|&c| c as f64 * (n / c as f64).log2()).sum::<f64>() / 8.0;
        // Chunk flags, block length, block mode, stream size, then the block flags.
        const FLAGS: usize = 10;
        for level in 1..=9 {
            let enc = ClCodec::encode(&src, level);
            assert_eq!(ClCodec::decode(&enc, src.len(), level).unwrap(), src, "level {level}");
            let by_class = if enc[5] == fast_block::MODE { enc[FLAGS] & 3 == 3 } else { enc[FLAGS] & 7 == 7 };
            assert!(by_class, "level {level}: literal mode");
            let ratio = enc.len() as f64 / order0;
            assert!(ratio < 0.75, "level {level}: {ratio:.4} times the order-0 entropy");
        }
        // The decoder of mode 1 takes 2 to 64 classes and refuses any other shift.
        let enc = ClCodec::encode(&src, 6);
        let shift_at = FLAGS + lit_payload_offset(&enc[FLAGS..]);
        assert!((3..=5).contains(&enc[shift_at]), "shift {}", enc[shift_at]);
        for bad in [0, 1, 8, 255] {
            let mut broken = enc.clone();
            broken[shift_at] = bad;
            assert!(ClCodec::decode(&broken, src.len(), 6).is_err(), "shift {bad}");
        }
        // Another valid shift means other tables: the stream no longer matches them.
        let mut other = enc.clone();
        other[shift_at] = if enc[shift_at] == 3 { 4 } else { 3 };
        assert!(ClCodec::decode(&other, src.len(), 6).map_or(true, |d| d != src));
    }

    #[test]
    fn plan_picks_the_level_and_the_block_size() {
        use crate::traits::SegmentCodec;
        use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};

        let data = words(700 << 10, 5);
        let desc = StreamDescriptor::generic(StreamKind::Text);
        let need = |blk| encode_bytes(9, data.len(), blk);
        let mut plan = MemoryPlan::compute(4 * need(2048 << 10), data.len(), desc.kind, Tier::Turbo);
        let mut segment = |max_bytes| {
            plan.budget.max_bytes = max_bytes;
            let seg = ClCodec.encode_segment(&data, &desc, &plan, 9, 1).unwrap();
            assert_eq!(ClCodec.decode_segment(&seg, &desc, &plan, 0, 1).unwrap(), data);
            (seg[1], block_lens(&seg[10..]))
        };
        // Room for the level's own block size: one block holds the whole segment.
        assert_eq!(segment(need(2048 << 10)), (9, vec![data.len()]));
        // Less room: the level stays, with the largest block that fits.
        let (level, lens) = segment(need(512 << 10));
        assert_eq!((level, lens.iter().max()), (9, Some(&(512 << 10))));
        let (level, lens) = segment(need(64 << 10));
        assert_eq!((level, lens.iter().max()), (9, Some(&(64 << 10))));
        // Not even the smallest block fits: a lower level codes the segment.
        let (level, _) = segment(need(64 << 10) - 1);
        assert!((1..9).contains(&level), "level {level}");
    }

    /// Workers the scheduler runs for `level` and `seg`-byte segments under `max_mem`.
    fn turbo_workers(level: i32, seg: usize, max_mem: usize) -> usize {
        max_mem / encode_worker_bytes(level, seg).min(max_mem)
    }

    #[test]
    fn long_segments_fit_the_default_ceiling() {
        use crate::traits::Block;
        use uz_kernels::{MemoryPlan, StreamKind, Tier};

        const MIB: usize = 1 << 20;
        // 16 MiB segments: levels 5 to 7 run two workers under the default 256 MiB, where
        // a tree over their whole window (64 to 128 MiB) left one.
        for level in 5..=7 {
            assert_eq!(turbo_workers(level, 16 * MIB, 256 * MIB), 2, "level {level}");
        }
        // 64 MiB segments: every level codes them under 512 MiB and levels 5 to 7
        // under 256 MiB, with smaller blocks when the plan is tight.
        for (max_mem, levels) in [(512 * MIB, 5..=9), (256 * MIB, 5..=7)] {
            for level in levels {
                let budget = encode_worker_bytes(level, 64 * MIB).min(max_mem);
                let len = grown(64 * MIB);
                let plan = MemoryPlan::compute(budget, len, StreamKind::Text, Tier::Turbo);
                assert!(ClCodec::fits(&plan, len, level), "{} MiB, level {level}", max_mem / MIB);
            }
        }
        // 4 MiB segments keep their former budget: the tree covers the segment, no tier.
        for level in 6..=9 {
            let p = opt_params(level);
            let len = grown(4 * MIB);
            assert_eq!(match_table_bytes(level, len), BTMatchFinder::table_bytes(len, p.max_win, false));
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "codes 9 and 21 MiB at levels 6 and 8: run in release")]
    fn far_copies_past_the_dense_window_roundtrip() {
        use crate::traits::Block;
        // Words from a small dictionary, with eight random phrases of 32 bytes and eight of
        // 128 each repeated 6 MiB (level 6: mid tier) or 20 MiB (level 8: far tier) later,
        // past the 4 MiB dense window. `plain` has other random phrases at the repeats. A
        // random byte costs a literal 8 bits or more: a repeat the coder finds saves about
        // 3/4 of its length. The output must also decode.
        for (dist, len, level) in [(6usize << 20, 9usize << 20, 6), (20 << 20, 21 << 20, 8)] {
            let mut src = words(len, dist as u64);
            let mut plain = src.clone();
            let mut ideal = 0;
            for i in 0..16 {
                let phrase_len = if i < 8 { 32 } else { 128 };
                let from = 100_003 + i * 4099;
                let to = from + dist + 1 + 3 * i;
                let phrase = noise(phrase_len, 77 + i as u64, 0);
                src[from..from + phrase_len].copy_from_slice(&phrase);
                src[to..to + phrase_len].copy_from_slice(&phrase);
                plain[from..from + phrase_len].copy_from_slice(&phrase);
                plain[to..to + phrase_len].copy_from_slice(&noise(phrase_len, 991 + i as u64, 0));
                ideal += phrase_len * 6 / 8;
            }
            let enc = ClCodec::encode(&src, level);
            assert_eq!(ClCodec::decode(&enc, len, level).unwrap(), src, "level {level}");
            let saved = ClCodec::encode(&plain, level).len() as i64 - enc.len() as i64;
            assert!(saved >= ideal as i64 / 2, "level {level}: saved {saved} of {ideal} B");
        }
    }

    #[test]
    fn a_dense_level_nine_tree_needs_a_full_worker_budget() {
        const SEG: usize = 64 << 20;
        let tiered = encode_worker_bytes(9, SEG);
        let dense = encode_worker_bytes_with(9, SEG, true);
        assert!(dense > tiered);
        assert_eq!(turbo_worker_budget(9, SEG, dense - 1), tiered);
        assert_eq!(turbo_worker_budget(9, SEG, dense), dense);
        assert_eq!(turbo_worker_budget(9, SEG, 512 << 20), tiered);
        assert_eq!(opt_params(9).max_win, 1 << DIST_BITS);
    }

    #[test]
    fn a_roomy_plan_codes_levels_6_and_7_with_one_dense_tree() {
        use crate::traits::Block;
        use uz_kernels::{MemoryPlan, StreamKind, Tier};
        const MIB: usize = 1 << 20;
        // A tight ceiling keeps the tiered budget (as many workers as before), a roomy one
        // takes the dense tree; level 8 never does.
        for level in 6..=7 {
            assert_eq!(turbo_worker_budget(level, 16 * MIB, 256 * MIB), encode_worker_bytes(level, 16 * MIB));
            let roomy = turbo_worker_budget(level, 64 * MIB, 16000 * MIB);
            assert!(roomy > encode_worker_bytes(level, 64 * MIB), "level {level}");
            assert_eq!(roomy, encode_worker_bytes_with(level, 64 * MIB, true));
        }
        assert_eq!(turbo_worker_budget(8, 64 * MIB, 16000 * MIB), encode_worker_bytes(8, 64 * MIB));
        // A 6 MiB-back copy in a 12 MiB segment at level 6: the dense tree finds it as the tiers
        // do, and the segment decodes.
        let len = 12 * MIB;
        let mut src = words(len, 5);
        for i in 0..16 {
            let from = 100_003 + i * 4099;
            let phrase = noise(128, 77 + i as u64, 0);
            src[from..from + 128].copy_from_slice(&phrase);
            src[from + (6 << 20)..from + (6 << 20) + 128].copy_from_slice(&phrase);
        }
        let code = |budget: usize| {
            let plan = MemoryPlan::compute(budget, len, StreamKind::Generic, Tier::Turbo);
            let mut out = Vec::new();
            ClCodec::encode_into(&src, 6, &plan, &mut out);
            assert_eq!(ClCodec::decode(&out, len, 6).unwrap(), src);
            out.len()
        };
        let tiered = code(encode_worker_bytes(6, len));
        let dense = code(encode_worker_bytes_with(6, len, true));
        assert!(dense <= tiered, "dense {dense} vs tiered {tiered}");
    }

    #[test]
    fn budgets_cover_every_level_and_the_old_decode_rule() {
        use crate::traits::Block;
        use uz_kernels::{MemoryPlan, StreamKind, Tier};

        // A plan admits segments of 256 MiB at most, transform growth included.
        for seg in [1usize, 4096, 300 << 10, 4 << 20, 64 << 20, 200 << 20] {
            let mut last = 0;
            for level in 1..=9 {
                // A worker budget is a plan in which the level fits, for the segment and
                // for what a transform may add to it, and it never shrinks with the level.
                let budget = encode_worker_bytes(level, seg);
                let len = grown(seg);
                let plan = MemoryPlan::compute(budget, len, StreamKind::Generic, Tier::Turbo);
                assert_eq!(plan.budget.block_or_seg_bytes, len, "segment {seg}, level {level}");
                assert!(ClCodec::fits(&plan, len, level), "segment {seg}, level {level}");
                assert!(budget >= last);
                last = budget;
            }
            // The decode budget admits the segment and the buffers of the largest block.
            let len = grown(seg);
            let plan = MemoryPlan::compute(decode_worker_bytes(seg, len), len, StreamKind::Generic, Tier::Turbo);
            assert!(ClCodec::decode_fits(&plan, len, 9));
            assert!(plan.budget.max_bytes - decode_floor(len) > 5 * MAX_BLOCK.min(len));
        }

        // Archives written under the former rule (fixed tables per level, and 64 or 8192
        // scratch bytes per input byte) decode under the new one with the same plan.
        const OLD_TABLE_MIB: [usize; 9] = [4, 5, 8, 16, 96, 192, 320, 640, 704];
        let mut accepted = 0;
        for max in [16usize << 20, 64 << 20, 256 << 20, 1 << 30, 16 << 30] {
            for len in [1usize, 1000, 100_000, 1 << 20, 4 << 20, 16 << 20, 100 << 20] {
                for level in 1..=9usize {
                    let plan = MemoryPlan::compute(max, len, StreamKind::Text, Tier::Turbo);
                    let tables = OLD_TABLE_MIB[level - 1] << 20;
                    let factor = if level >= 5 { 8192 } else { 64 };
                    let old_fits = tables <= plan.budget.context_table_bytes
                        && len.checked_mul(factor).is_some_and(|n| n + 10 + tables <= max);
                    if old_fits {
                        accepted += 1;
                        assert!(ClCodec::decode_fits(&plan, len, level as i32));
                        assert!(max - decode_floor(len) > 5 * MAX_BLOCK.min(len));
                    }
                }
            }
        }
        assert!(accepted > 100, "the sweep should cover plans the old rule accepted");
    }

    /// Regression (exp turbo-seg256-decode-plan-reject): `uz-cli c --tier turbo --level 9
    /// --mem 8000 --threads 16 --seg-mb 256` wrote 256 MiB segments that the same binary
    /// refused at decode ("segment exceeds its tier or memory plan"): the decode budget was
    /// twice the segment plus the block buffers, and its plan granted a segment only 15/32
    /// of that, 261,550,560 bytes for a 268,435,456-byte segment.
    #[test]
    fn decode_plan_admits_every_segment_the_encoder_admits() {
        use crate::traits::Block;
        use uz_kernels::{MemoryPlan, StreamKind, Tier};

        const MIB: usize = 1 << 20;
        let kind = StreamKind::Generic;
        for mem in [64 * MIB, 256 * MIB, 600 * MIB, 1024 * MIB, 8000 * MIB] {
            for seg in [4 * MIB, 64 * MIB, 91 * MIB, 100 * MIB, 128 * MIB, 200 * MIB, 256 * MIB] {
                for level in 1..=9 {
                    // The scheduler codes a transformed segment under this plan: it admits
                    // `tlen` bytes at most (the codec validates against it).
                    let enc_budget = encode_worker_bytes(level, seg).min(mem);
                    let longest = MemoryPlan::compute(enc_budget, usize::MAX, kind, Tier::Turbo)
                        .budget
                        .block_or_seg_bytes;
                    for tlen in [seg.min(longest), longest] {
                        let enc = MemoryPlan::compute(enc_budget, tlen, kind, Tier::Turbo);
                        assert_eq!(enc.budget.block_or_seg_bytes, tlen);
                        // The decoder builds its plan from the same archive header fields,
                        // under its own ceiling (`decode_budget_for_segment`).
                        let dec_budget = decode_worker_bytes(seg, tlen).min(mem);
                        let dec = MemoryPlan::compute(dec_budget, tlen, kind, Tier::Turbo);
                        let at = format!("mem {} MiB, seg {} MiB, level {level}, tlen {tlen}", mem / MIB, seg / MIB);
                        assert!(dec.budget.block_or_seg_bytes >= tlen, "{at}: {:?}", dec.budget);
                        assert!(tlen + 10 <= dec.budget.max_bytes, "{at}");
                        assert!(dec.budget.max_bytes <= mem, "{at}: the decoder ceiling still bounds it");
                        if (1..=level).any(|l| ClCodec::fits(&enc, tlen, l)) {
                            assert!(ClCodec::decode_fits(&dec, tlen, level), "{at}");
                        }
                    }
                }
            }
        }
        // The exact case of the report, and the budget at 64 MiB segments is unchanged.
        let len = 256 * MIB;
        let plan = MemoryPlan::compute(decode_worker_bytes(len, len), len, kind, Tier::Turbo);
        assert_eq!(plan.budget.block_or_seg_bytes, len);
        let len64 = grown(64 * MIB);
        assert_eq!(
            decode_worker_bytes(64 * MIB, len64),
            decode_floor(len64) + 5 * MAX_BLOCK + 1024
        );
    }

    #[test]
    fn compact_seq_roundtrips_offset_and_type() {
        for off_type in 0..=4u8 {
            for off in [0u32, 1, 16, (1 << 26) - 1, 1 << 27] {
                let s = Seq::new(17, 5, off, off_type);
                assert_eq!(s.ll, 17);
                assert_eq!(s.ml, 5);
                assert_eq!(s.off(), off);
                assert_eq!(s.off_type(), off_type);
            }
        }
    }

    #[test]
    fn compact_edges_recover_distance_and_length() {
        for kind in 0..=4 {
            let mut rep = [13, 17, 29, 41];
            let off = rep.get(kind as usize).copied().unwrap_or(12345);
            apply_rep_update(&mut rep, kind, off);
            for first in [0, 2, 65536, 1 << 21] {
                for parent in 0..OptNode::MAX_SLOTS {
                    let node = OptNode::matched(rep, 2, first, kind, parent);
                    assert_eq!(node.match_detail(), (first, kind));
                    assert_eq!(node.rep[0], off);
                    assert_eq!(node.lit_run(), 0);
                    assert_eq!(node.parent(), parent);
                }
            }
            for parent in 0..OptNode::MAX_SLOTS {
                let node = OptNode::literal(rep, 1 << 21, parent);
                assert_eq!((node.lit_run(), node.parent()), (1 << 21, parent));
            }
        }
    }

    /// Multi-state parse of `src` as one block: the final DP price, the parse, and the
    /// DP arrays it came from.
    struct DpBlock {
        price: u32,
        seqs: Vec<Seq>,
        last_ll: u32,
        end_rep: [u32; 4],
        dp_price: Vec<u32>,
        dp: Vec<OptNode>,
    }

    const DP_TEST_REP: [u32; 4] = [1, 4, 8, 16];

    /// Every match the level-6 finder reports at each position of `src`, packed as the
    /// optimal parser stores them.
    fn dp_test_matches(src: &[u8]) -> (Vec<u32>, Vec<u32>) {
        let n = src.len();
        let p = opt_params(6);
        let mut mf = BTMatchFinder::new();
        mf.init(n, p.max_win, p.depth, false);
        let mut words = Vec::new();
        let mut m_start = vec![0u32; n + 1];
        let mut tmp = [Match::default(); 300];
        for pos in 0..n {
            m_start[pos] = words.len() as u32;
            let nm = mf.find_matches(src, pos, n, n, p.nice_len, &mut tmp);
            append_matches(&mut words, &tmp[..nm]);
        }
        m_start[n] = words.len() as u32;
        (m_start, words)
    }

    /// One lookahead DP pass over `src` as a single block with prices `pm`.
    fn dp_test_block<const K: usize>(
        src: &[u8],
        pm: &PriceModel,
        matches: &(Vec<u32>, Vec<u32>),
        states: DpStates,
    ) -> DpBlock {
        let n = src.len();
        let stride = K;
        let mut dp_price = vec![0u32; (n + 1) * price_stride(K)];
        let mut dp = vec![OptNode::default(); (n + 1) * stride];
        let mut search = OptSearch::new(0, 0);
        run_dp_pass_mode::<false, true, K>(
            src,
            0,
            n,
            n,
            opt_params(6).nice_len,
            &DP_TEST_REP,
            0,
            pm,
            &matches.0,
            &matches.1,
            &mut dp_price,
            &mut dp,
            &mut search,
            states,
        );
        let mut seqs = Vec::new();
        let (last_ll, end_rep) = backtrack_dp(&dp_price, &dp, stride, n, &mut seqs);
        let price = *dp_price[price_idx(K, n, 0)..price_idx(K, n, K)].iter().min().unwrap();
        DpBlock { price, seqs, last_ll, end_rep, dp_price, dp }
    }

    fn dp_test_parse(src: &[u8], pm: &PriceModel, states: DpStates) -> DpBlock {
        let matches = dp_test_matches(src);
        match states.slots {
            1 => dp_test_block::<1>(src, pm, &matches, states),
            2 => dp_test_block::<2>(src, pm, &matches, states),
            4 => dp_test_block::<4>(src, pm, &matches, states),
            _ => dp_test_block::<8>(src, pm, &matches, states),
        }
    }

    /// Prices a parse from scratch with the DP's own formulas: literals under the
    /// decoder's rep0, run-length slots, tokens by sequence position and run class,
    /// offsets by match length. Equal to the DP price only if backtracking returned the
    /// exact state sequence the DP priced.
    fn dp_test_parse_price(
        pm: &PriceModel,
        src: &[u8],
        seqs: &[Seq],
        last_ll: u32,
        init_rep: &[u32; 4],
    ) -> u32 {
        let lit = |pos: usize, rep0: u32| match pm.lit_mode {
            0 => pm.lit_cost_mode::<0>(src, pos, rep0),
            1 => pm.lit_cost_mode::<1>(src, pos, rep0),
            2 => pm.lit_cost_mode::<2>(src, pos, rep0),
            3 => pm.lit_cost_mode::<3>(src, pos, rep0),
            4 => pm.lit_cost_mode::<4>(src, pos, rep0),
            5 => pm.lit_cost_mode::<5>(src, pos, rep0),
            _ => pm.lit_cost_mode::<6>(src, pos, rep0),
        };
        let mut rep = *init_rep;
        let mut pos = 0usize;
        let mut total = 0u32;
        for s in seqs {
            let start = pos;
            for _ in 0..s.ll {
                total += lit(pos, rep[0]);
                pos += 1;
            }
            total += pm.extra_ll_cost(s.ll);
            let (tc, llc) = (pm.tok_ctx(src, start), s.ll.min(3) as usize);
            let (ml, ot) = (s.ml, s.off_type());
            total += if ml == 1 {
                u32::from(pm.short_rep_dp[tc][llc])
            } else {
                let tok = u32::from(pm.tok_dp[tc][llc][ot as usize][(ml - 2).min(11) as usize])
                    + pm.extra_ml_cost(ml);
                if ot == 4 {
                    let (slot, tail) = pm.offset_slot_tail(s.off());
                    tok + u32::from(pm.off_slot[(ml - 2).min(3) as usize][slot]) + tail
                } else {
                    tok
                }
            };
            if ml >= 2 {
                apply_rep_update(&mut rep, ot, s.off());
            }
            pos += ml as usize;
        }
        for _ in 0..last_ll {
            total += lit(pos, rep[0]);
            pos += 1;
        }
        total + pm.extra_ll_cost(last_ll)
    }

    /// Lookahead (match + literal + rep0) edges on the parse `backtrack_dp` follows.
    fn dp_test_lookahead_edges(b: &DpBlock, stride: usize, n: usize) -> usize {
        let at = |i: usize, s: usize| b.dp[i * stride + s];
        let mut s = (0..stride).min_by_key(|&s| b.dp_price[price_idx(stride, n, s)]).unwrap();
        let mut i = n;
        let mut count = 0;
        while i > 0 {
            let nd = at(i, s);
            if nd.lit_run() > 0 {
                i -= nd.lit_run() as usize;
            } else {
                let (pre_ml, _) = nd.match_detail();
                count += usize::from(pre_ml > 0);
                i -= nd.ml as usize + if pre_ml > 0 { 1 + pre_ml as usize } else { 0 };
            }
            s = nd.parent();
        }
        count
    }

    fn xorshift_bytes(seed: u64) -> impl FnMut() -> u8 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        }
    }

    /// Records whose tail repeats only far back, two literals after a head that also has
    /// a near copy. The near head is cheaper, so a single-state parse leaves the head with
    /// rep0 at the near distance and codes the tail as a far normal match; a parser that
    /// keeps the far head's state as well codes the tail as a rep0 match.
    fn rep0_gap_input(records: usize) -> Vec<u8> {
        let mut byte = xorshift_bytes(0x9E37_79B9_7F4A_7C15);
        let mut field = |len: usize| (0..len).map(|_| byte()).collect::<Vec<u8>>();
        let recs: Vec<_> = (0..records).map(|_| (field(24), field(1), field(40))).collect();
        let mut out = Vec::new();
        for (head, z1, tail) in &recs {
            out.extend_from_slice(head);
            out.extend_from_slice(z1);
            out.extend(field(2));
            out.extend_from_slice(tail);
        }
        out.extend(field(32 << 10));
        for (head, z1, tail) in &recs {
            out.extend_from_slice(head);
            out.extend(field(4));
            out.extend_from_slice(head);
            out.extend_from_slice(z1);
            out.extend(field(2));
            out.extend_from_slice(tail);
        }
        out
    }

    #[test]
    fn multi_state_dp_keeps_the_far_rep0_through_a_literal_gap() {
        let src = rep0_gap_input(64);
        let pm = PriceModel::new_default(true);
        let single = dp_test_parse(&src, &pm, DpStates::SINGLE);
        let multi = dp_test_parse(&src, &pm, DpStates { slots: 2, last_only: false });
        let rep0_tails = |b: &DpBlock| {
            b.seqs.iter().filter(|s| s.off_type() == 0 && s.ml >= 40 && s.ll >= 2).count()
        };
        assert!(
            multi.price < single.price,
            "two states {} vs one {}",
            multi.price,
            single.price
        );
        assert_eq!(rep0_tails(&single), 0);
        assert!(rep0_tails(&multi) >= 60, "rep0 tails {}", rep0_tails(&multi));
        // The coded chunk shrinks too, and decodes.
        let code = |states: DpStates| {
            let mut st = WorkerEncState::for_level(6);
            let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
            opt.states = Some(states);
            let out = chunk(&src, 6, &mut st);
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&out, &mut dec, &mut DecompressScratch::new()).unwrap();
            assert!(dec.iter().zip(&src).all(|(d, s)| unsafe { d.assume_init() } == *s));
            out.len()
        };
        let (one, two) = (code(DpStates::SINGLE), code(DpStates { slots: 2, last_only: false }));
        assert!(two < one, "coded {two} vs {one}");
    }

    /// Inputs that exercise every DP edge: text, binary records with literal gaps,
    /// runs, and the crafted rep0 gaps.
    fn dp_edge_inputs() -> Vec<Vec<u8>> {
        let mut byte = xorshift_bytes(7);
        let mut recs = Vec::new();
        for r in 0..3000u32 {
            recs.extend_from_slice(&(r * 4).to_le_bytes());
            recs.extend_from_slice(&[0, 0, (r % 7) as u8, byte() & 3]);
            recs.extend_from_slice(b"rec:");
            recs.push(byte());
        }
        let mut runs = Vec::new();
        for r in 0..400usize {
            runs.extend(core::iter::repeat_n(b'a' + (r % 3) as u8, 3 + r % 9));
            runs.extend_from_slice(b"xyzw"[..1 + r % 4].as_ref());
        }
        vec![words(40_000, 3), recs, runs, rep0_gap_input(48)]
    }

    #[test]
    fn multi_state_backtracking_follows_the_exact_state_sequence() {
        let configs = [
            DpStates::SINGLE,
            DpStates { slots: 2, last_only: false },
            DpStates { slots: 4, last_only: false },
            DpStates { slots: 8, last_only: false },
        ];
        // Per config: literal runs, short reps, matches by offset type, lookahead edges.
        let mut seen = [[0usize; 8]; 4];
        for (k, src) in dp_edge_inputs().iter().enumerate() {
            // Default prices, then prices fitted to a first parse (literal contexts and
            // a non-flat token table), so both price shapes are covered.
            let mut fitted = PriceModel::new_default(true);
            let first = dp_test_parse(src, &fitted, DpStates::SINGLE);
            let hist = TableHistory::new();
            let mut hs = LitModeHistScratch::new();
            update_prices_from_parse(
                src, 0, &first.seqs, first.last_ll, &DP_TEST_REP, &hist, &mut fitted, &mut hs, false,
            );
            let matches = dp_test_matches(src);
            for pm in [&*PriceModel::new_default(true), &*fitted] {
                for (c, &states) in configs.iter().enumerate() {
                    let b = match states.slots {
                        1 => dp_test_block::<1>(src, pm, &matches, states),
                        2 => dp_test_block::<2>(src, pm, &matches, states),
                        4 => dp_test_block::<4>(src, pm, &matches, states),
                        _ => dp_test_block::<8>(src, pm, &matches, states),
                    };
                    let ctx = format!("input {k}, {states:?}, lit mode {}", pm.lit_mode);
                    check_parse(src, 0, src.len(), &b.seqs, b.last_ll, &DP_TEST_REP, &b.end_rep)
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    let priced = dp_test_parse_price(pm, src, &b.seqs, b.last_ll, &DP_TEST_REP);
                    assert_eq!(priced, b.price, "{ctx}");
                    let t = &mut seen[c];
                    t[0] += b.seqs.iter().filter(|s| s.ll > 0).count();
                    t[1] += b.seqs.iter().filter(|s| s.ml == 1).count();
                    for s in b.seqs.iter().filter(|s| s.ml >= 2) {
                        t[2 + s.off_type() as usize] += 1;
                    }
                    t[7] += dp_test_lookahead_edges(&b, states.slots, src.len());
                }
            }
        }
        // Every edge kind was on the checked parses of every config.
        for (c, t) in seen.iter().enumerate() {
            assert!(t.iter().all(|&n| n > 0), "{:?}: edges seen {t:?}", configs[c]);
        }
    }

    #[test]
    fn windowed_multi_state_parse_is_exact_across_window_edges() {
        let two = DpStates { slots: 2, last_only: false };
        let four = DpStates { slots: 4, ..two };
        let eight = DpStates { slots: 8, ..two };
        for (k, src) in dp_edge_inputs().iter().enumerate() {
            // Prices refitted to a first parse, as the last pass of a block sees them.
            let mut fitted = PriceModel::new_default(true);
            let first = dp_test_parse(src, &fitted, DpStates::SINGLE);
            let mut hs = LitModeHistScratch::new();
            let hist = TableHistory::new();
            update_prices_from_parse(
                src, 0, &first.seqs, first.last_ll, &DP_TEST_REP, &hist, &mut fitted, &mut hs, false,
            );
            let matches = dp_test_matches(src);
            for pm in [&*PriceModel::new_default(true), &*fitted] {
                // Windows of at most 41, 799 and 14 positions: many window edges, inside
                // literal runs too.
                for (states, cap) in [(two, 2 * 64), (four, 4 * 1000), (eight, 8 * 17)] {
                    let mut dp_price = vec![0u32; cap];
                    let mut dp = vec![OptNode::default(); cap];
                    let mut seqs = vec![Seq::new(9, 9, 9, 4)];
                    let (last_ll, end_rep, price) = run_dp_windows::<false, true>(
                        src,
                        0,
                        src.len(),
                        opt_params(6).nice_len,
                        &DP_TEST_REP,
                        pm,
                        &matches.0,
                        &matches.1,
                        &mut dp_price,
                        &mut dp,
                        &mut seqs,
                        &mut OptSearch::new(0, 0),
                        states,
                    )
                    .unwrap();
                    let ctx = format!("input {k}, {states:?}, {cap} entries");
                    check_parse(src, 0, src.len(), &seqs, last_ll, &DP_TEST_REP, &end_rep)
                        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    let priced = dp_test_parse_price(pm, src, &seqs, last_ll, &DP_TEST_REP);
                    assert_eq!(u64::from(priced), price, "{ctx}");
                }
            }
        }
    }

    #[test]
    fn windows_resume_inside_a_literal_run_at_its_paid_price() {
        // A run of 3 costs 3000 and a run of 4 costs nothing, so the 4th literal adds
        // more than 2000 below the price the run already paid. Windows of 3 positions
        // over incompressible bytes start the second window with a carried run of 3.
        let mut pm = PriceModel::new_default(true);
        pm.extra_ll[0] = 3000;
        pm.extra_ll[1] = 0;
        pm.rebuild_luts();
        let mut next = xorshift_bytes(224);
        let src: Vec<u8> = (0..40).map(|_| next()).collect();
        let matches = dp_test_matches(&src);
        let states = DpStates { slots: 2, last_only: false };
        let mut dp_price = vec![0u32; 12];
        let mut dp = vec![OptNode::default(); 12];
        let mut seqs = Vec::new();
        let (last_ll, end_rep, price) = run_dp_windows::<false, true>(
            &src,
            0,
            src.len(),
            opt_params(6).nice_len,
            &DP_TEST_REP,
            &pm,
            &matches.0,
            &matches.1,
            &mut dp_price,
            &mut dp,
            &mut seqs,
            &mut OptSearch::new(0, 0),
            states,
        )
        .unwrap();
        check_parse(&src, 0, src.len(), &seqs, last_ll, &DP_TEST_REP, &end_rep).unwrap();
        assert_eq!(u64::from(dp_test_parse_price(&pm, &src, &seqs, last_ll, &DP_TEST_REP)), price);
    }

    #[test]
    fn multi_state_chunks_roundtrip_and_reuse_buffers() {
        let inputs = dp_edge_inputs();
        let mixed: Vec<u8> = inputs.concat();
        for level in [6, 9] {
            for states in [
                DpStates { slots: 2, last_only: false },
                DpStates { slots: 4, last_only: false },
                DpStates { slots: 4, last_only: true },
            ] {
                let code = |src: &[u8], st: &mut WorkerEncState| {
                    let mut out = Vec::new();
                    compress_chunk_dispatch(src, level, level == 9, &mut out, st, &mut Vec::new());
                    out
                };
                let fresh = |src: &[u8]| {
                    let mut st = WorkerEncState::for_level(level);
                    let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
                    opt.states = Some(states);
                    code(src, &mut st)
                };
                let a = fresh(&mixed);
                let mut dec = vec![MaybeUninit::new(0u8); mixed.len()];
                decompress_chunk(&a, &mut dec, &mut DecompressScratch::new()).unwrap();
                let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
                assert_eq!(got, mixed, "level {level}, {states:?}");
                // One worker state coding two chunks gives the bytes fresh states give.
                let mut st = WorkerEncState::for_level(level);
                let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
                opt.states = Some(states);
                assert_eq!(code(&inputs[1], &mut st), fresh(&inputs[1]));
                assert_eq!(code(&mixed, &mut st), a, "level {level}, {states:?}: reuse");
            }
        }
    }

    #[test]
    fn multi_state_tiny_blocks_do_not_panic() {
        let mut sc = DecompressScratch::new();
        for len in 1..=20usize {
            let mut next_b = xorshift_bytes(len as u64 + 1);
            let src: Vec<u8> = (0..len).map(|_| next_b()).collect();
            let configs = [
                None,
                Some(DpStates { slots: 2, last_only: false }),
                Some(DpStates { slots: 4, last_only: false }),
                Some(DpStates { slots: 8, last_only: false }),
            ];
            for cfg in configs {
                let mut st = WorkerEncState::for_level(9);
                let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
                opt.states = cfg;
                let mut out = Vec::new();
                compress_chunk_dispatch(&src, 9, true, &mut out, &mut st, &mut Vec::new());
                let mut dec = vec![MaybeUninit::new(0u8); len];
                decompress_chunk(&out, &mut dec, &mut sc).unwrap();
                let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
                assert_eq!(got, src, "tiny block len={len}, cfg={cfg:?}");
            }
        }
    }

    /// Takes the states the last pass of each block kept since the previous call.
    fn take_last_pass_slots() -> Vec<usize> {
        LAST_PASS_SLOTS.with(|v| core::mem::take(&mut *v.borrow_mut()))
    }

    #[test]
    fn long_cover_picks_last_pass_states_at_exact_thresholds() {
        let four = DpStates { slots: 4, last_only: true };
        // No position skipped: the block is as long as the searched positions.
        let pick = |searched: u32, long: u32, level: DpStates| {
            LongCover { searched, long }.last_pass(level, searched as usize).slots
        };
        let n = 20 * LongCover::MIN_SEARCHED;
        // 6/20 and above: one state; 3/20 up to 6/20: two; below: the level's.
        assert_eq!(pick(n, n, four), 1);
        assert_eq!(pick(n, n / 20 * 6, four), 1);
        assert_eq!(pick(n, n / 20 * 6 - 1, four), 2);
        assert_eq!(pick(n, n / 20 * 3, four), 2);
        assert_eq!(pick(n, n / 20 * 3 - 1, four), 4);
        assert_eq!(pick(n, 0, four), 4);
        // Too few searched positions: no signal, the level's states.
        assert_eq!(pick(LongCover::MIN_SEARCHED - 1, LongCover::MIN_SEARCHED - 1, four), 4);
        assert_eq!(pick(LongCover::MIN_SEARCHED, LongCover::MIN_SEARCHED, four), 1);
        // No overflow at the counters' limit.
        assert_eq!(pick(u32::MAX, u32::MAX, four), 1);
        assert_eq!(pick(u32::MAX, u32::MAX / 20 * 3 - 1, four), 4);
        // Levels that keep one or two states, or several in every pass, never adapt.
        for level in [
            DpStates { slots: 1, last_only: true },
            DpStates { slots: 2, last_only: true },
            DpStates { slots: 4, last_only: false },
            DpStates { slots: 8, last_only: false },
        ] {
            assert_eq!(LongCover { searched: n, long: n }.last_pass(level, n as usize), level);
        }
        let eight = DpStates { slots: 8, last_only: true };
        assert_eq!(pick(n, 0, eight), 8);
        assert_eq!(pick(n, n, eight), 1);
        // Searched positions under 1/32 of the block (the rest skipped inside very long
        // matches): the level's states, whatever the coverage.
        let full = LongCover { searched: n, long: n };
        assert_eq!(full.last_pass(four, 32 * n as usize).slots, 1);
        assert_eq!(full.last_pass(four, 32 * n as usize + 1).slots, 4);
        assert_eq!(full.last_pass(four, usize::MAX).slots, 4);
        // Counting: only a longest match of `LONG_LEN` or more is long.
        let mut c = LongCover::default();
        for longest in [0, 2, LongCover::LONG_LEN - 1, LongCover::LONG_LEN, 300] {
            c.add(longest);
        }
        assert_eq!((c.searched, c.long), (5, 2));
    }

    /// Copies of `rec`-byte records drawn from a small pool, one byte changed in each
    /// copy: a long match starts at most positions when `rec` is well above 32.
    fn record_copies(len: usize, rec: usize, seed: u64) -> Vec<u8> {
        let mut byte = xorshift_bytes(seed);
        let pool: Vec<Vec<u8>> = (0..32).map(|_| (0..rec).map(|_| byte()).collect()).collect();
        let mut out = Vec::with_capacity(len + rec);
        while out.len() < len {
            let start = out.len();
            out.extend_from_slice(&pool[usize::from(byte()) % pool.len()]);
            let at = start + (usize::from(byte()) | usize::from(byte()) << 8) % rec;
            out[at] = byte();
        }
        out.truncate(len);
        out
    }

    /// Runs of one byte, 40 to 119 long, between random bytes: long matches that overlap
    /// the bytes they copy (distance 1).
    fn long_runs(len: usize, seed: u64) -> Vec<u8> {
        let mut byte = xorshift_bytes(seed);
        let mut out = Vec::with_capacity(len + 128);
        while out.len() < len {
            let b = byte();
            let run = 40 + usize::from(byte()) % 80;
            out.extend(core::iter::repeat_n(b, run));
            out.extend((0..3).map(|_| byte()));
        }
        out.truncate(len);
        out
    }

    /// Codes `src` as one level-9 chunk in blocks of at most 64 KiB, with the states of
    /// `cfg` (`None`: adaptive), checks the roundtrip and returns the chunk and the
    /// states of every block's last pass.
    fn code_l9_small_blocks(src: &[u8], cfg: Option<DpStates>) -> (Vec<u8>, Vec<usize>) {
        let opts = ChunkOpts {
            level: 9,
            allow_replay: false,
            bcj: false,
            opt_blk: OPT_MIN_BLOCK,
        };
        let mut st = WorkerEncState::for_level(9);
        let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
        opt.states = cfg;
        take_last_pass_slots();
        let mut out = Vec::new();
        compress_chunk(src, opts, &mut out, &mut st, &mut Vec::new());
        let slots = take_last_pass_slots();
        let mut dec = vec![MaybeUninit::new(0u8); src.len()];
        decompress_chunk(&out, &mut dec, &mut DecompressScratch::new()).unwrap();
        let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
        assert!(got == src, "roundtrip, {cfg:?}");
        (out, slots)
    }

    #[test]
    fn adaptive_last_pass_switches_states_between_blocks_and_roundtrips() {
        // Text (few long matches), redundant records and long overlapping runs (mostly
        // long matches), then records halfway, alternating so consecutive blocks change K.
        let piece = OPT_MIN_BLOCK;
        let mut src = Vec::new();
        for r in 0..3u64 {
            src.extend(words(piece, 20 + r));
            src.extend(record_copies(piece, 200, 30 + r));
            src.extend(words(piece, 40 + r));
            src.extend(long_runs(piece, 50 + r));
            src.extend(record_copies(piece, 48, 60 + r));
        }
        let (adaptive, slots) = code_l9_small_blocks(&src, None);
        for k in [1, 2, 4] {
            assert!(slots.contains(&k), "K={k} never chosen: {slots:?}");
        }
        let switches = slots.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(switches >= 6, "{switches} switches: {slots:?}");
        // Deterministic, and the fixed level states give another, also valid, parse.
        assert_eq!(code_l9_small_blocks(&src, None).0, adaptive);
        let (fixed, fixed_slots) =
            code_l9_small_blocks(&src, Some(DpStates { slots: 4, last_only: true }));
        assert!(fixed_slots.iter().all(|&k| k == 4));
        assert_ne!(fixed, adaptive);
        // The level-9 path with replay (whole-file API) roundtrips the same input.
        let mut st = WorkerEncState::for_level(9);
        let mut out = Vec::new();
        compress_chunk_dispatch(&src, 9, true, &mut out, &mut st, &mut Vec::new());
        let mut dec = vec![MaybeUninit::new(0u8); src.len()];
        decompress_chunk(&out, &mut dec, &mut DecompressScratch::new()).unwrap();
        assert!(dec.iter().zip(&src).all(|(d, s)| unsafe { d.assume_init() } == *s));
    }

    #[test]
    fn explicit_dp_states_override_the_adaptive_choice() {
        let mut src = record_copies(2 * OPT_MIN_BLOCK, 200, 70);
        src.extend(words(2 * OPT_MIN_BLOCK, 71));
        let (_, adaptive) = code_l9_small_blocks(&src, None);
        assert!(adaptive.contains(&1) && adaptive.contains(&4), "{adaptive:?}");
        for cfg in [
            DpStates { slots: 1, last_only: true },
            DpStates { slots: 2, last_only: true },
            DpStates { slots: 4, last_only: true },
            DpStates { slots: 8, last_only: true },
            DpStates { slots: 4, last_only: false },
        ] {
            let (_, slots) = code_l9_small_blocks(&src, Some(cfg));
            assert!(!slots.is_empty() && slots.iter().all(|&k| k == cfg.slots), "{cfg:?}: {slots:?}");
        }
    }

    #[test]
    fn levels_below_8_code_the_same_bytes_as_before_adaptive_states() {
        // Levels 6 and 7 keep one state: the adaptive path must equal their fixed states.
        let mut src = record_copies(OPT_MIN_BLOCK, 200, 80);
        src.extend(words(OPT_MIN_BLOCK, 81));
        src.extend(long_runs(OPT_MIN_BLOCK, 82));
        for level in 6..=7 {
            let code = |cfg: Option<DpStates>| {
                let mut st = WorkerEncState::for_level(level);
                let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
                opt.states = cfg;
                take_last_pass_slots();
                let out = chunk(&src, level, &mut st);
                (out, take_last_pass_slots())
            };
            let (adaptive, slots) = code(None);
            let fixed = code(Some(DpStates { slots: opt_params(level).dp_slots, last_only: true }));
            assert_eq!(adaptive, fixed.0, "level {level}");
            assert!(slots.iter().all(|&k| k == 1), "level {level}: {slots:?}");
        }
    }

    #[test]
    fn multi_state_inputs_keep_four_states() {
        // A useful rep0 after a literal run, short runs (price ties between equal
        // copies) and text: few long matches, so the last pass keeps K=4 and codes the
        // bytes the fixed level states code.
        let four = Some(DpStates { slots: 4, last_only: true });
        for (k, src) in dp_edge_inputs().iter().enumerate() {
            let (adaptive, slots) = code_l9_small_blocks(src, None);
            assert!(slots.iter().all(|&s| s == 4), "input {k}: {slots:?}");
            assert_eq!(adaptive, code_l9_small_blocks(src, four).0, "input {k}");
        }
    }

    #[test]
    fn multi_state_window_boundary_preserves_skipped_long_match() {
        use crate::traits::SegmentCodec;
        use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};

        // 1 MiB block at K=4: dp.len() = 1_048_577, max_win = 262_143, 5 windows of 209_716 B,
        // so window 2 ends at w1 = 419_432. Placing a 200 KiB exact repeat at w1 - 1 = 419_431
        // triggers a skip run past w1; before the boundary snap, matches at 419_431 clamped to
        // len 1 (< 2) while 419_432 had empty m_start, forcing ~190 KiB of literal emission.
        let n = 1usize << 20;
        let rep_len = 200usize << 10;
        let boundary = 419_432usize;
        let src_base = words(n, 12);
        let shared = words(rep_len, 11);

        let mut at_minus1 = src_base.clone();
        at_minus1[..rep_len].copy_from_slice(&shared);
        at_minus1[boundary - 1..boundary - 1 + rep_len].copy_from_slice(&shared);

        let mut without_copy = Vec::with_capacity(n - rep_len);
        without_copy.extend_from_slice(&at_minus1[..boundary - 1]);
        without_copy.extend_from_slice(&at_minus1[boundary - 1 + rep_len..]);

        let desc = StreamDescriptor::generic(StreamKind::Text);
        let plan = MemoryPlan::compute(256 << 20, n, desc.kind, Tier::Turbo);

        take_last_pass_slots();
        let enc_m1 = ClCodec.encode_segment(&at_minus1, &desc, &plan, 9, 1).unwrap();
        // The windows only exist with several states: text keeps the level's four.
        let slots = take_last_pass_slots();
        assert!(!slots.is_empty() && slots.iter().all(|&k| k == 4), "{slots:?}");
        let dec_m1 = ClCodec.decode_segment(&enc_m1, &desc, &plan, 9, n).unwrap();
        assert_eq!(dec_m1, at_minus1);

        let plan_no = MemoryPlan::compute(256 << 20, without_copy.len(), desc.kind, Tier::Turbo);
        let enc_no = ClCodec.encode_segment(&without_copy, &desc, &plan_no, 9, 1).unwrap();

        let added = enc_m1.len() as isize - enc_no.len() as isize;
        assert!(
            added < 4096,
            "second 200 KiB copy at window-boundary-1 lost long match: enc_m1={} enc_no={} added={added}",
            enc_m1.len(),
            enc_no.len()
        );
    }

    #[test]
    fn length_slots_and_prices_match_wire_encoding() {
        let pm = PriceModel::new_default(true);
        for len in 0..=1 << 21 {
            let (slot, tail, bits) = len_to_slot(len);
            assert_eq!(LEN_TABLES.base[slot as usize] + tail, len);
            assert!(tail < 1 << bits);
            let raw = u32::from(bits) * PRICE_SCALE;
            assert_eq!(pm.extra_ll_cost(len + 3), u32::from(pm.extra_ll[slot as usize]) + raw);
            assert_eq!(pm.extra_ml_cost(len + 13), u32::from(pm.extra_ml[slot as usize]) + raw);
        }
    }

    #[test]
    fn literal_run_prices_telescope() {
        let mut pm = PriceModel::new_default(true);
        pm.extra_ll[0] = 900;
        pm.extra_ll[1] = 64;
        pm.rebuild_luts();
        assert!(core::mem::size_of::<PriceModel>() <= 38 * 1024);
        let mut sum = 0i32;
        for (lr, &inc) in pm.extra_ll_inc.iter().enumerate() {
            sum += i32::from(inc);
            assert_eq!(sum, pm.extra_ll_cost(lr as u32 + 1) as i32, "run {}", lr + 1);
        }
        let raw: [u16; 244] = core::array::from_fn(|i| i as u16 + 10);
        pm.set_tok_row(2, &raw);
        for llc in 0..4 {
            assert_eq!(pm.short_rep_dp[2][llc], raw[240 + llc]);
            for ot in 0..5 {
                for mlc in 0..12 {
                    assert_eq!(pm.tok_dp[2][llc][ot][mlc], raw[ot * 48 + mlc * 4 + llc]);
                }
            }
        }
    }

    #[test]
    fn multi_block_table_history_survives_raw_literal_only_and_replay() {
        // Mix coded sequenced blocks, raw incompressible blocks, literal-only residual blocks,
        // RLE replay triggers, and repeated similar blocks in one chunk so table history
        // rollback/commit stays exact at levels 1, 4, 6, and 9.
        let mut src = Vec::new();
        let w = words(300_000, 11);
        src.extend_from_slice(&w);
        src.extend_from_slice(&noise(300_000, 22, 0)); // forces raw fallback block
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let skewed: Vec<u8> = (0..300_000)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 16) as u32 | 0x8000).trailing_zeros() as u8
            })
            .collect();
        src.extend_from_slice(&skewed); // forces literal-only block
        src.extend(std::iter::repeat_n(b'Z', 1024)); // triggers RLE replay at level 9
        src.extend_from_slice(&w); // similar to block 0: triggers reuse/patch after raw & lit-only

        for level in [1, 4, 6, 9] {
            let mut out = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&src, level, level == 9, &mut out, &mut st, &mut Vec::new());
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&out, &mut dec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, src, "multi-block table history mismatch at level {level}");
        }
    }

    fn xorshift(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Minimum assignment cost of `cost[..n][..n]` by enumerating every permutation.
    fn brute_force_assign(cost: &[[f64; 64]; 64], n: usize) -> f64 {
        fn rec(cost: &[[f64; 64]; 64], n: usize, i: usize, used: &mut [bool; 8], acc: f64) -> f64 {
            if i == n {
                return acc;
            }
            let mut best = f64::INFINITY;
            for j in 0..n {
                if !used[j] {
                    used[j] = true;
                    best = best.min(rec(cost, n, i + 1, used, acc + cost[i][j]));
                    used[j] = false;
                }
            }
            best
        }
        rec(cost, n, 0, &mut [false; 8], 0.0)
    }

    fn assert_bijection(assign: &[u8; 64], n: usize) {
        let mut seen = [false; 64];
        for &a in &assign[..n] {
            assert!(usize::from(a) < n && !seen[usize::from(a)], "not a bijection: {:?}", &assign[..n]);
            seen[usize::from(a)] = true;
        }
    }

    #[test]
    fn hungarian_matches_brute_force_up_to_7() {
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        for n in 1..=7usize {
            for trial in 0..200 {
                let mut cost = [[0.0f64; 64]; 64];
                for row in cost.iter_mut().take(n) {
                    for c in row.iter_mut().take(n) {
                        // Small integer costs on half the trials force many exact ties.
                        let r = xorshift(&mut seed);
                        *c = if trial % 2 == 0 { (r % 4) as f64 } else { (r % 100_000) as f64 * 0.37 };
                    }
                }
                let mut assign = [0u8; 64];
                hungarian_min_assign(&cost, n, &mut assign);
                assert_bijection(&assign, n);
                let got: f64 = (0..n).map(|i| cost[i][usize::from(assign[i])]).sum();
                let want = brute_force_assign(&cost, n);
                assert!((got - want).abs() < 1e-6, "n={n} trial={trial}: {got} vs {want}");
                // Deterministic: the same matrix gives the same assignment.
                let mut again = [0u8; 64];
                hungarian_min_assign(&cost, n, &mut again);
                assert_eq!(assign, again);
            }
        }
    }

    #[test]
    fn hungarian_recovers_permutation_at_64() {
        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        let mut perm: [u8; 64] = core::array::from_fn(|i| i as u8);
        for i in (1..64).rev() {
            perm.swap(i, (xorshift(&mut seed) % (i as u64 + 1)) as usize);
        }
        let mut cost = [[0.0f64; 64]; 64];
        for i in 0..64 {
            for j in 0..64 {
                cost[i][j] = if usize::from(perm[i]) == j { 1.0 } else { 10.0 + (xorshift(&mut seed) % 50) as f64 };
            }
        }
        let mut assign = [0u8; 64];
        hungarian_min_assign(&cost, 64, &mut assign);
        assert_eq!(assign, perm);
    }

    /// Cluster rows over disjoint symbol ranges (so every cluster has a distinct table),
    /// built from `k` clusters of 2 prev bytes each.
    fn synthetic_kl_counts(k: usize, seed: &mut u64) -> ([[u32; 256]; 256], [u32; 256]) {
        let mut cnt256 = [[0u32; 256]; 256];
        let mut prev_tot = [0u32; 256];
        let width = 256 / k;
        for p in 0..2 * k {
            let c = p % k;
            for s in 0..width {
                let sym = c * width + s;
                // Skewed within the cluster's range so tables are far from uniform, and few
                // enough that a fresh table header costs more than reusing an equal table.
                let v = 1 + (xorshift(seed) % 3) as u32 + ((width - s) / 8) as u32;
                cnt256[p][sym] = v;
                prev_tot[p] += v;
            }
        }
        (cnt256, prev_tot)
    }

    fn run_kl(
        cnt256: &[[u32; 256]; 256],
        prev_tot: &[u32; 256],
        k: usize,
        prev: Option<(&[u8; 64], &[[u16; 256]; 64])>,
    ) -> [u8; 256] {
        let mut nz_sym = Box::new([0u8; 65536]);
        let mut nz_off = [0u32; 257];
        let mut order = [0usize; 256];
        let n_act = prepare_kl_rows(cnt256, prev_tot, &mut nz_sym, &mut nz_off, &mut order);
        let mut rows = Box::new([[0u32; 256]; 64]);
        let mut work = KlWork::new();
        let mut map = [0u8; 256];
        kl_means_prepared(
            cnt256, prev_tot, &order[..n_act], &nz_sym, &nz_off, k, 6, None, prev, &mut rows,
            &mut work, &mut map,
        );
        if prev.is_some() {
            // The rows left in ccnt must be the exact aggregation of the final map.
            let mut want = Box::new([[0u32; 256]; 64]);
            let mut tots = [0u32; 64];
            aggregate_map_rows(cnt256, prev_tot, &map, k, &mut want, &mut tots);
            assert!(rows[..k] == want[..k], "ccnt out of step with map_out");
        }
        map
    }

    /// Previous 10-bit tables in which slot `perm[c]` holds the table of cluster `c`.
    fn prev_tables_permuted(
        cnt256: &[[u32; 256]; 256],
        prev_tot: &[u32; 256],
        map: &[u8; 256],
        k: usize,
        perm: &[u8; 64],
    ) -> ([u8; 64], Box<[[u16; 256]; 64]>) {
        let mut rows = Box::new([[0u32; 256]; 64]);
        let mut tots = [0u32; 64];
        aggregate_map_rows(cnt256, prev_tot, map, k, &mut rows, &mut tots);
        let mut prev_rows = Box::new([[0u16; 256]; 64]);
        let mut prev_pb = [0u8; 64];
        for c in 0..k {
            let slot = usize::from(perm[c]);
            rans::normalize_freqs::<10>(&rows[c], &mut prev_rows[slot]);
            prev_pb[slot] = 10;
        }
        (prev_pb, prev_rows)
    }

    /// `b[p] == f(a[p])` for one injective `f` over the active prev bytes.
    fn same_partition(a: &[u8; 256], b: &[u8; 256], prev_tot: &[u32; 256]) -> bool {
        let mut f = [u8::MAX; 64];
        let mut g = [u8::MAX; 64];
        for p in 0..256 {
            if prev_tot[p] == 0 {
                continue;
            }
            let (x, y) = (usize::from(a[p]), usize::from(b[p]));
            if (f[x] != u8::MAX && f[x] != b[p]) || (g[y] != u8::MAX && g[y] != a[p]) {
                return false;
            }
            f[x] = b[p];
            g[y] = a[p];
        }
        true
    }

    #[test]
    fn kl_relabel_recovers_permuted_tables_k_2_16_32_64() {
        let mut seed = 0x5151_A0A0_7777_1234u64;
        for k in [2usize, 16, 32, 64] {
            let (cnt256, prev_tot) = synthetic_kl_counts(k, &mut seed);
            let plain = run_kl(&cnt256, &prev_tot, k, None);
            assert!(plain.iter().all(|&c| usize::from(c) < k));
            let mut perm: [u8; 64] = core::array::from_fn(|i| i as u8);
            for i in (1..k).rev() {
                perm.swap(i, (xorshift(&mut seed) % (i as u64 + 1)) as usize);
            }
            if perm[..k].iter().enumerate().all(|(i, &p)| usize::from(p) == i) {
                perm.swap(0, 1);
            }
            let (prev_pb, prev_rows) = prev_tables_permuted(&cnt256, &prev_tot, &plain, k, &perm);
            let relabeled = run_kl(&cnt256, &prev_tot, k, Some((&prev_pb, &prev_rows)));
            assert!(relabeled.iter().all(|&c| usize::from(c) < k), "k={k}: id out of range");
            assert!(same_partition(&plain, &relabeled, &prev_tot), "k={k}: partition changed");
            assert!(same_partition(&relabeled, &plain, &prev_tot), "k={k}: not bijective");
            // Every cluster now sits on the slot holding its own previous table.
            for p in 0..256 {
                if prev_tot[p] != 0 {
                    assert_eq!(relabeled[p], perm[usize::from(plain[p])], "k={k} p={p}");
                }
            }
            // And the estimate the mode selection sees drops.
            let mut rows = Box::new([[0u32; 256]; 64]);
            let before =
                score_map_rows_loss::<10>(&cnt256, &prev_tot, &plain, k, &mut rows, &prev_pb, &prev_rows).0;
            let after =
                score_map_rows_loss::<10>(&cnt256, &prev_tot, &relabeled, k, &mut rows, &prev_pb, &prev_rows)
                    .0;
            assert!(after < before - KL_RELABEL_MIN_GAIN, "k={k}: {after} !< {before}");
        }
    }

    #[test]
    fn kl_relabel_keeps_identity_without_gain() {
        let mut seed = 0x0BAD_F00D_0BAD_F00Du64;
        let k = 16;
        let (cnt256, prev_tot) = synthetic_kl_counts(k, &mut seed);
        let plain = run_kl(&cnt256, &prev_tot, k, None);
        let mut rows = Box::new([[0u32; 256]; 64]);
        let mut tots = [0u32; 64];
        aggregate_map_rows(&cnt256, &prev_tot, &plain, k, &mut rows, &mut tots);

        // No previous 10-bit table at all (empty history, or only 11/12-bit tables).
        let mut map = plain;
        let empty_rows = Box::new([[0u16; 256]; 64]);
        let mut hist = KlHistory::of(&[0u8; 64], &empty_rows);
        assert!(!relabel_kl_clusters(&mut map, &mut rows.clone(), &tots, k, &mut hist));
        let mut hist = KlHistory::of(&[12u8; 64], &empty_rows);
        assert!(!relabel_kl_clusters(&mut map, &mut rows.clone(), &tots, k, &mut hist));
        assert_eq!(map, plain);

        // History already aligned with the identity.
        let ident: [u8; 64] = core::array::from_fn(|i| i as u8);
        let (prev_pb, prev_rows) = prev_tables_permuted(&cnt256, &prev_tot, &plain, k, &ident);
        let mut hist = KlHistory::of(&prev_pb, &prev_rows);
        assert!(!relabel_kl_clusters(&mut map, &mut rows.clone(), &tots, k, &mut hist));
        assert_eq!(map, plain);

        // Every slot holds the same table: all bijections tie, identity stays.
        let mut same_rows = Box::new([[0u16; 256]; 64]);
        for j in 1..k {
            same_rows[j] = prev_rows[0];
        }
        same_rows[0] = prev_rows[0];
        let mut hist = KlHistory::of(&prev_pb, &same_rows);
        assert!(!relabel_kl_clusters(&mut map, &mut rows.clone(), &tots, k, &mut hist));
        assert_eq!(map, plain);

        // Empty clusters: rows with no symbols cost the same in every slot.
        let zero_rows = Box::new([[0u32; 256]; 64]);
        let mut hist = KlHistory::of(&prev_pb, &prev_rows);
        assert!(!relabel_kl_clusters(&mut map, &mut zero_rows.clone(), &[0u32; 64], k, &mut hist));
        assert_eq!(map, plain);

        // A gain under KL_RELABEL_MIN_GAIN is not taken.
        let mut cost = [[5.0f64; 64]; 64];
        for (i, row) in cost.iter_mut().enumerate().take(4) {
            row[i] = 1.0;
        }
        cost[0][1] = 0.6;
        cost[1][0] = 1.2;
        let mut assign = [0u8; 64];
        hungarian_min_assign(&cost, 4, &mut assign);
        assert_eq!(&assign[..4], &[1, 0, 2, 3]);
        assert!(!kl_relabel_beats_identity(&cost, 4, &assign));
    }

    #[test]
    fn kl_relabel_costs_matches_reference_scorer() {
        fn ref_costs(
            rows: &[[u32; 256]; 64],
            tots: &[u32; 64],
            k: usize,
            prev_pb: &[u8; 64],
            prev_rows: &[[u16; 256]; 64],
        ) -> [[f64; 64]; 64] {
            let mut want = [[0.0f64; 64]; 64];
            for i in 0..k {
                let fresh = score_ctx_bytes_loss::<10, true>(&rows[i], tots[i], None).0;
                for j in 0..k {
                    let c = if tots[i] == 0 || prev_pb[j] != 10 {
                        fresh
                    } else {
                        score_ctx_bytes_loss::<10, true>(&rows[i], tots[i], Some(&prev_rows[j][..])).0
                    };
                    want[i][j] = if i == j { c } else { c + KL_RELABEL_MOVE_PENALTY };
                }
            }
            want
        }

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for &k in &[16usize, 64usize] {
            let mut rows = Box::new([[0u32; 256]; 64]);
            let mut tots = [0u32; 64];
            let mut prev_rows = Box::new([[0u16; 256]; 64]);
            let mut prev_pb = [0u8; 64];

            // Row 0: empty (tot == 0)
            // Row 1: active == 1
            rows[1][42] = 5_000;
            // Row 2: active == 2 with exact reuse candidate
            rows[2][10] = 3_000;
            rows[2][200] = 1_000;
            // Row 3: dense row with high tot (triggers deletions for pf=1, 64, 65, 1023)
            for s in 0..256 {
                rows[3][s] = 100 + ((xorshift(&mut seed) % 500) as u32);
            }
            // Rows 4..k-1: mix of sparse and moderate rows across varying totals
            for i in 4..k {
                if i % 9 == 0 {
                    continue; // another tot == 0
                }
                let n_syms = 2 + (xorshift(&mut seed) % if i % 3 == 0 { 80 } else { 12 }) as usize;
                let scale = match i % 4 {
                    0 => 1u32,
                    1 => 25u32,
                    2 => 400u32,
                    _ => 3000u32,
                };
                for _ in 0..n_syms {
                    let s = (xorshift(&mut seed) % 256) as usize;
                    rows[i][s] += (1 + (xorshift(&mut seed) % 20) as u32) * scale;
                }
            }
            for i in 0..k {
                tots[i] = rows[i].iter().sum();
            }

            // Build prev_rows covering pf == 0, 1, 64, 65, large pf, and non-10 prev_pb.
            for j in 0..k {
                prev_pb[j] = match j % 6 {
                    5 => 12,
                    4 => 0,
                    _ => 10,
                };
                if j == 0 {
                    prev_rows[j][10] = 768;
                    prev_rows[j][200] = 256;
                } else if j == 1 {
                    prev_rows[j][0] = 1;
                    prev_rows[j][1] = 64;
                    prev_rows[j][2] = 65;
                    prev_rows[j][3] = 512;
                    prev_rows[j][4] = 382;
                } else if j == 2 {
                    prev_rows[j][255] = 1023;
                    prev_rows[j][254] = 1;
                } else {
                    let mut rem = 1024u32;
                    for step in 0..24 {
                        if rem == 0 {
                            break;
                        }
                        let s = (xorshift(&mut seed) % 256) as usize;
                        if prev_rows[j][s] != 0 {
                            continue;
                        }
                        let take = if step == 23 {
                            rem
                        } else {
                            ((xorshift(&mut seed) % rem as u64) as u32).max(1)
                        };
                        prev_rows[j][s] = take as u16;
                        rem -= take;
                    }
                }
            }

            let want = ref_costs(&rows, &tots, k, &prev_pb, &prev_rows);
            let mut got = [[0.0f64; 64]; 64];
            let mut hist = KlHistory::of(&prev_pb, &prev_rows);
            assert!(kl_relabel_costs(&rows, &tots, k, &mut hist, &mut got));
            for i in 0..k {
                for j in 0..k {
                    assert_eq!(
                        got[i][j].to_bits(),
                        want[i][j].to_bits(),
                        "k={k} mismatch at ({i}, {j}): got={} want={}",
                        got[i][j],
                        want[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn kl_cluster_map_roundtrips_16_32_64_and_sticky_reuse() {
        // Generate blocks with high-cardinality prev bytes grouped into non-contiguous modular
        // clusters (`prev % n_clusters`), defeating both `prev >> shift` (mode 6) and
        // `top-K` (which collapses 190+ equiprobable prev bytes into one fallback).
        let gen_clustered = |len: usize, clusters: usize, mut seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(len);
            let mut prev = 0u8;
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let cls = usize::from(prev) % clusters;
                let r = ((seed >> 24) as u8) & 15;
                // Deterministic 8-bit spread per cluster + 4-bit entropy so literals stay
                // slightly below 8 bpb overall (triggering coded literal blocks, not raw).
                let v = ((cls * 7 + usize::from(r)) & 0xFF) as u8;
                out.push(v);
                prev = v;
            }
            out
        };

        // Case A: Test direct pack/unpack roundtrip for K = 16 (4-bit), 32, and 64 (6-bit).
        for nctx in [8usize, 16, 32, 64] {
            let map: [u8; 256] = core::array::from_fn(|i| ((i * 5 + 3) % nctx) as u8);
            let mut packed = Vec::new();
            pack_kl_ctx_map(&map, nctx, &mut packed);
            assert_eq!(packed.len(), if nctx <= 16 { 128 } else { 192 });
            let mut bp = 0usize;
            let mut decoded = [0u8; 256];
            assert!(unpack_kl_ctx_map(&packed, &mut bp, nctx, &mut decoded));
            assert_eq!(bp, packed.len());
            assert_eq!(decoded, map);
        }

        // Case B: Full compress_chunk_dispatch -> decompress_chunk with >= 3 coded blocks +
        // raw incompressible block in the middle; verify 0x80..=0xBF fresh KL map AND
        // 0xC0 sticky reuse headers appear on real encoded blocks.
        let b0 = gen_clustered(260_000, 16, 0x1111_2222_3333_4444);
        let b_raw = noise(260_000, 0x9999_8888_7777_6666, 0);
        let b1 = gen_clustered(260_000, 16, 0x5555_6666_7777_8888);
        let b2 = gen_clustered(260_000, 16, 0xAAAA_BBBB_CCCC_DDDD);
        let mut src = Vec::with_capacity(b0.len() * 4);
        src.extend_from_slice(&b0);
        src.extend_from_slice(&b_raw);
        src.extend_from_slice(&b1);
        src.extend_from_slice(&b2);

        for level in [4, 6] {
            let mut chunk = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&src, level, false, &mut chunk, &mut st, &mut Vec::new());
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&chunk, &mut dec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, src, "KL cluster roundtrip mismatch at level {level}");

            if level == 6 {
                let mut p = 1usize;
                if chunk[0] & 1 != 0 {
                    let nsegs = get_u32(&chunk[p..]) as usize;
                    p += 4 + nsegs.div_ceil(8);
                }
                let mut saw_fresh_kl = false;
                let mut saw_sticky_kl = false;
                while p < chunk.len() {
                    let blen = get_u32(&chunk[p..]) as usize;
                    let bmode = chunk[p + 4];
                    p += 5;
                    if bmode == 0 {
                        p += blen;
                        continue;
                    }
                    let csize = get_u32(&chunk[p..]) as usize;
                    let blk = &chunk[p + 4..p + 4 + csize];
                    p += 4 + csize;
                    let lmode = blk[0] & 7;
                    if lmode == 2 || lmode == 3 {
                        let hdr = blk[lit_payload_offset(blk)];
                        if (0x80..=0xBF).contains(&hdr) {
                            saw_fresh_kl = true;
                        } else if hdr == 0xC0 {
                            saw_sticky_kl = true;
                        }
                    }
                }
                assert!(saw_fresh_kl, "expected at least one fresh KL cluster block");
                assert!(saw_sticky_kl, "expected at least one 0xC0 sticky reuse KL block");
            }
        }

        // Case C: Corrupt KL headers & maps must be rejected cleanly.
        let mut sc = DecompressScratch::new();
        let make_lit2_chunk = |hdr: u8, map_payload: &[u8]| -> (Vec<u8>, usize) {
            let mut blk = Vec::new();
            blk.push(2); // lit_mode = 2, has_align4 = false
            put_varint_u32(&mut blk, 16); // n_lits
            put_varint_u32(&mut blk, 0); // n_seqs
            blk.push(hdr);
            blk.extend_from_slice(map_payload);
            let mut c = Vec::new();
            c.push(0); // chunk_flags
            put_u32(&mut c, 16); // blk_len
            c.push(1); // compressed block
            put_u32(&mut c, blk.len() as u32);
            c.extend_from_slice(&blk);
            (c, 16)
        };
        let mut reject = |hdr: u8, payload: &[u8]| {
            let (c, len) = make_lit2_chunk(hdr, payload);
            let mut dst = vec![MaybeUninit::<u8>::uninit(); len];
            assert!(
                decompress_chunk(&c, &mut dst, &mut sc).is_err(),
                "hdr={hdr:#x} len={} must be rejected",
                payload.len()
            );
        };
        reject(0, &[]); // k == 0
        reject(0x80, &[0u8; 128]); // nctx == 1
        reject(0xC0, &[]); // sticky reuse with empty TableHistory
        reject(0x8B, &[0x0Cu8; 128]); // nctx == 12 (0x80|11), nibble value 12 >= 12
        let mut bad_6bit = [0u8; 192];
        bad_6bit[0] = 32; // entry 0 = 32 >= nctx (32) for hdr = 0x80 | 31 = 0x9F
        reject(0x9F, &bad_6bit);
        reject(0x8F, &[0u8; 100]); // truncated 4-bit map (< 128 B)
        reject(0x9F, &[0u8; 150]); // truncated 6-bit map (< 192 B)
    }

    #[test]
    fn lit_o2_kl_roundtrips_and_rejects_corrupt() {
        // Case A: Direct pack/unpack roundtrip for 16 (512 B), 32 (768 B), and 64 (768 B).
        for nctx in [16usize, 32, 64] {
            let map: [u8; 1024] = core::array::from_fn(|i| ((i * 7 + 5) % nctx) as u8);
            let mut packed = Vec::new();
            pack_kl_o2_map(&map, nctx, &mut packed);
            assert_eq!(packed.len(), if nctx <= 16 { 512 } else { 768 });
            let mut bp = 0usize;
            let mut decoded = [0u8; 1024];
            assert!(unpack_kl_o2_map(&packed, &mut bp, nctx, &mut decoded));
            assert_eq!(bp, packed.len());
            assert_eq!(decoded, map);
        }

        // Case B: Synthesize multi-block Order-2 stream where `prev1` alone is identical across
        // all 4 `PREV2_CLS4` classes, while `(PREV2_CLS4[prev2], prev1)` tightly predicts the next
        // byte (with noise block in between so sticky `0xC1` reuse crosses a raw block).
        let gen_o2 = |len: usize, mut seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(len);
            let mut prev1 = b' ';
            let mut prev2 = b' ';
            for i in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let r1 = ((seed >> 24) as u8) & 15;
                let r2 = ((seed >> 32) as u8) & 3;
                let b = if i % 3 == 0 {
                    // Emit 16 distinct bytes per PREV2_CLS4 class (64 choices -> defeats LZ matches).
                    match r2 {
                        0 => r1,             // <= 0x20 (class 0)
                        1 => b'0' + r1,      // digit/punct (class 1)
                        2 => b'a' + r1,      // ASCII alpha (class 2)
                        _ => 0x80 + r1,      // >= 0x80 (class 3)
                    }
                } else if i % 3 == 1 {
                    // Emit 16 shared `prev1` bytes independent of `prev2`.
                    b'A' + r1
                } else {
                    // Target byte depends strongly on BOTH `PREV2_CLS4[prev2]` and `prev1`,
                    // spread across 16 values per cluster (4 bits/byte; Order-1 sees 6 bits/byte).
                    let c2 = PREV2_CLS4[prev2 as usize];
                    let p1 = prev1.wrapping_sub(b'A') & 15;
                    let cls = (c2 * 16 + p1) & 63;
                    (cls.wrapping_mul(4)).wrapping_add(r1)
                };
                out.push(b);
                prev2 = prev1;
                prev1 = b;
            }
            out
        };

        let b0 = gen_o2(260_000, 0x1020_3040_5060_7080);
        let b_raw = noise(260_000, 0x9999_8888_7777_6666, 0);
        let b1 = gen_o2(260_000, 0x2030_4050_6070_8090);
        let b2 = gen_o2(260_000, 0x3040_5060_7080_90A0);
        let mut src = Vec::with_capacity(b0.len() * 4);
        src.extend_from_slice(&b0);
        src.extend_from_slice(&b_raw);
        src.extend_from_slice(&b1);
        src.extend_from_slice(&b2);

        let mut chunk = Vec::new();
        let mut st = WorkerEncState::for_level(6);
        compress_chunk_dispatch(&src, 6, false, &mut chunk, &mut st, &mut Vec::new());
        let mut dec = vec![MaybeUninit::new(0u8); src.len()];
        decompress_chunk(&chunk, &mut dec, &mut DecompressScratch::new()).unwrap();
        let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
        assert_eq!(got, src, "Order-2 KL roundtrip mismatch");
        assert_prefixes(&chunk, &src, "Order-2 KL");

        let mut p = 1usize;
        if chunk[0] & 1 != 0 {
            let nsegs = get_u32(&chunk[p..]) as usize;
            p += 4 + nsegs.div_ceil(8);
        }
        let mut saw_fresh_o2 = false;
        let mut saw_sticky_o2 = false;
        while p < chunk.len() {
            let blen = get_u32(&chunk[p..]) as usize;
            let bmode = chunk[p + 4];
            p += 5;
            if bmode == 0 {
                p += blen;
                continue;
            }
            let csize = get_u32(&chunk[p..]) as usize;
            let blk = &chunk[p + 4..p + 4 + csize];
            p += 4 + csize;
            if (blk[0] & 7) == 2 {
                let hdr = blk[lit_payload_offset(blk)];
                if (0xC2..=0xC4).contains(&hdr) {
                    saw_fresh_o2 = true;
                } else if hdr == 0xC1 {
                    saw_sticky_o2 = true;
                }
            }
        }
        assert!(saw_fresh_o2, "expected fresh Order-2 KL header (0xC2..=0xC4)");
        assert!(saw_sticky_o2, "expected sticky Order-2 KL header (0xC1)");

        // Case C: Corrupt Order-2 headers & maps must be rejected cleanly.
        let mut sc = DecompressScratch::new();
        let make_chunk = |lmode: u8, hdr: u8, payload: &[u8]| -> Vec<u8> {
            let mut blk = Vec::new();
            blk.push(lmode);
            put_varint_u32(&mut blk, 16);
            put_varint_u32(&mut blk, 0);
            blk.push(hdr);
            blk.extend_from_slice(payload);
            let mut c = vec![0u8];
            put_u32(&mut c, 16);
            c.push(1);
            put_u32(&mut c, blk.len() as u32);
            c.extend_from_slice(&blk);
            c
        };
        let mut bad32 = [0u8; 768];
        bad32[0] = 32; // entry 0 = 32 >= 32 for hdr 0xC3
        for (name, c) in [
            ("sticky O2 empty hist", make_chunk(2, 0xC1, &[])),
            ("reserved hdr 0xC5", make_chunk(2, 0xC5, &[0u8; 768])),
            ("O2 on lit_mode 3", make_chunk(3, 0xC2, &[0u8; 512])),
            ("truncated 16-ctx O2", make_chunk(2, 0xC2, &[0u8; 400])),
            ("truncated 64-ctx O2", make_chunk(2, 0xC4, &[0u8; 700])),
            ("out-of-range 32-ctx O2", make_chunk(2, 0xC3, &bad32)),
        ] {
            let mut dst = vec![MaybeUninit::<u8>::uninit(); 16];
            assert!(
                decompress_chunk(&c, &mut dst, &mut sc).is_err(),
                "{name} must be rejected"
            );
        }
    }

    #[test]
    fn tok_pos4_roundtrips_and_rejects_corrupt() {
        // Build multi-block 4-byte-aligned records whose tokens strictly alternate between
        // two phases (pos & 3 == 0: rep0 ml=2, ll=2; pos & 3 == 1..3 suppressed), then
        // mix in records starting at pos & 3 == 2 (rep0 ml=3, ll=1) across > 512 KiB.
        let mut src = Vec::with_capacity(640 * 1024);
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_b = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 24) as u8
        };
        for idx in 0..(160 * 1024usize) {
            if (idx / 2048) & 1 == 0 {
                // Sequence at p4 == 0: 2 repeated bytes (`A`, `B`) followed by 2 random bytes,
                // so `prev` before the next sequence is uniform noise while `pos & 3` is exact.
                src.push(0x41);
                src.push(0x42);
                src.push(next_b());
                src.push(next_b());
                if idx % 16 == 0 {
                    src.extend_from_slice(&[0x41, 0x42, 0x41, 0x42]);
                }
            } else {
                // Phase-shifted 4-byte records: 3 repeated bytes (`z`, `3`, `3`) + 1 random byte.
                if idx % 2048 == 0 {
                    src.push(next_b());
                }
                src.push(0x7A);
                src.push(0x33);
                src.push(0x33);
                src.push(next_b());
                if idx % 2048 == 2047 {
                    src.push(next_b());
                    src.push(next_b());
                    src.push(next_b());
                }
            }
        }

        for level in [6, 7] {
            let mut chunk = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&src, level, false, &mut chunk, &mut st, &mut Vec::new());
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&chunk, &mut dec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, src, "tok_pos4 roundtrip mismatch at level {level}");

            let mut p = 1usize;
            if chunk[0] & 1 != 0 {
                let nsegs = get_u32(&chunk[p..]) as usize;
                p += 4 + nsegs.div_ceil(8);
            }
            let mut blk_cnt = 0usize;
            let mut saw_tok_pos4 = false;
            while p < chunk.len() {
                let blen = get_u32(&chunk[p..]) as usize;
                let bmode = chunk[p + 4];
                p += 5;
                if bmode == 0 {
                    p += blen;
                    continue;
                }
                blk_cnt += 1;
                let csize = get_u32(&chunk[p..]) as usize;
                let flags = chunk[p + 4];
                if (flags & 16) != 0 {
                    saw_tok_pos4 = true;
                }
                p += 4 + csize;
            }
            assert!(blk_cnt >= 2, "expected multiple coded blocks at level {level}");
            assert!(saw_tok_pos4, "expected tok_pos4 flag (bit 4) at level {level}");
        }

        // Minimal 1-block tok_pos4 chunk: seq0 at p4=0 (ll=1 'A', ml=2 rep0=1 -> "AAA"),
        // seq1 at p4=3 (ll=1 'B', ml=4 rep0=1 -> "BBBBB"). Total 8 bytes.
        let build_custom_tok4 = |flags: u8, c0: u32, c1: u32, c2: u32, trunc_hdr: bool| -> Vec<u8> {
            let mut blk = Vec::new();
            blk.push(flags);
            put_varint_u32(&mut blk, 2); // n_lits
            put_varint_u32(&mut blk, 2); // n_seqs
            for _ in 0..4 {
                put_varint_u32(&mut blk, 0);
            }
            if (flags & 8) != 0 {
                put_varint_u32(&mut blk, 0); // n_a4
            }
            put_varint_u32(&mut blk, 0); // last_ll
            put_varint_u32(&mut blk, 0); // ell_sz
            put_varint_u32(&mut blk, 0); // eml_sz
            put_varint_u32(&mut blk, 0); // eb_sz
            let mut scratch = Vec::new();
            rans4_encode_with_hist::<11>(b"AB", 256, &mut blk, &mut scratch, None, None);
            if trunc_hdr {
                blk.extend_from_slice(&[0x80u8; 2]);
            } else {
                put_varint_u32(&mut blk, c0);
                put_varint_u32(&mut blk, c1);
                put_varint_u32(&mut blk, c2);
                rans4_encode_with_hist::<12>(&[1u8], 244, &mut blk, &mut scratch, None, None);
                rans4_encode_with_hist::<12>(&[], 244, &mut blk, &mut scratch, None, None);
                rans4_encode_with_hist::<12>(&[], 244, &mut blk, &mut scratch, None, None);
                rans4_encode_with_hist::<12>(&[9u8], 244, &mut blk, &mut scratch, None, None);
                for _ in 0..4 {
                    rans4_encode_with_hist::<10>(&[], 64, &mut blk, &mut scratch, None, None);
                }
                rans4_encode_with_hist::<10>(&[], 48, &mut blk, &mut scratch, None, None);
                rans4_encode_with_hist::<10>(&[], 48, &mut blk, &mut scratch, None, None);
            }
            let mut chunk = Vec::new();
            chunk.push(0); // chunk_flags
            put_u32(&mut chunk, 8);
            chunk.push(1);
            put_u32(&mut chunk, blk.len() as u32);
            chunk.extend_from_slice(&blk);
            chunk
        };

        let valid = build_custom_tok4(16, 1, 0, 0, false);
        let mut out = vec![MaybeUninit::<u8>::uninit(); 8];
        decompress_chunk(&valid, &mut out, &mut DecompressScratch::new()).unwrap();
        let got: Vec<u8> = out.iter().map(|d| unsafe { d.assume_init() }).collect();
        assert_eq!(&got, b"AAABBBBB");

        for (name, bad) in [
            ("reserved flag bit 32", build_custom_tok4(16 | 32, 1, 0, 0, false)),
            ("truncated header", build_custom_tok4(16, 1, 0, 0, true)),
            ("counts sum > n_seqs", build_custom_tok4(16, 2, 1, 0, false)),
            ("perturbed phase counts", build_custom_tok4(16, 0, 1, 0, false)),
        ] {
            let mut dst = vec![MaybeUninit::<u8>::uninit(); 8];
            assert!(
                decompress_chunk(&bad, &mut dst, &mut DecompressScratch::new()).is_err(),
                "{name} must be rejected"
            );
        }
    }

    #[test]
    fn tok_prev_roundtrips_and_rejects_corrupt() {
        // Synthesize multi-block text-like records with variable lengths (breaking pos & 3
        // alignment) where the byte immediately preceding each sequence strongly predicts the
        // next token (after '\n' -> long match, after ' ' -> short match + 1 lit, after ':' ->
        // rep match, after ',' -> 2 lits + short match).
        let mut src = Vec::with_capacity(640 * 1024);
        let words: [&[u8]; 8] = [
            b"dictionary",
            b"encyclopedia",
            b"compression",
            b"entropy",
            b"transform",
            b"context",
            b"modeling",
            b"archive",
        ];
        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_u = || -> usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        while src.len() < 600 * 1024 {
            let w0 = words[next_u() & 7];
            let w1 = words[next_u() & 7];
            src.push(b'\n');
            src.extend_from_slice(w0);
            src.push(b':');
            src.push(b'0' + (next_u() % 10) as u8);
            src.extend_from_slice(w1);
            src.push(b',');
            src.push(b'a' + (next_u() % 26) as u8);
            src.push(b'a' + (next_u() % 26) as u8);
            src.extend_from_slice(&w0[..4]);
            src.push(b' ');
            src.extend_from_slice(&w1[..5]);
        }

        for level in [6, 7] {
            let mut chunk = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&src, level, false, &mut chunk, &mut st, &mut Vec::new());
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&chunk, &mut dec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, src, "tok_prev roundtrip mismatch at level {level}");

            let mut p = 1usize;
            if chunk[0] & 1 != 0 {
                let nsegs = get_u32(&chunk[p..]) as usize;
                p += 4 + nsegs.div_ceil(8);
            }
            let mut saw_tok_prev = false;
            while p < chunk.len() {
                let blen = get_u32(&chunk[p..]) as usize;
                let bmode = chunk[p + 4];
                p += 5;
                if bmode == 0 {
                    p += blen;
                    continue;
                }
                let csize = get_u32(&chunk[p..]) as usize;
                let flags = chunk[p + 4];
                let lm = flags & 7;
                if lm != 4 && (flags & 32) != 0 {
                    saw_tok_prev = true;
                }
                p += 4 + csize;
            }
            assert!(saw_tok_prev, "expected tok_prev flag (bit 5) at level {level}");
        }

        // Crafted 2-block chunk testing fresh KL-8 (`0x87`) followed by sticky reuse (`0xC0`):
        // seq0 at pos=0 (prev=0 -> map[0]=0): ll=1 'A', ml=2 rep0=1 -> "AAA"
        // seq1 at pos=3 (prev='A' -> map['A']=5): ll=1 'B', ml=4 rep0=1 -> "BBBBB"
        let build_block = |hdr: u8, map_opt: Option<&[u8; 256]>, nctx: usize, streams: &[&[u8]]| -> Vec<u8> {
            let mut blk = Vec::new();
            blk.push(32); // lit_mode=0, has_tok_prev=true
            put_varint_u32(&mut blk, 2); // n_lits
            put_varint_u32(&mut blk, 2); // n_seqs
            for _ in 0..4 {
                put_varint_u32(&mut blk, 0);
            }
            put_varint_u32(&mut blk, 0); // last_ll
            put_varint_u32(&mut blk, 0); // ell_sz
            put_varint_u32(&mut blk, 0); // eml_sz
            put_varint_u32(&mut blk, 0); // eb_sz
            let mut scratch = Vec::new();
            rans4_encode_with_hist::<11>(b"AB", 256, &mut blk, &mut scratch, None, None);
            blk.push(hdr);
            if let Some(m) = map_opt {
                pack_tok_prev_map(m, nctx, &mut blk);
            }
            for s in &streams[..nctx - 1] {
                put_varint_u32(&mut blk, s.len() as u32);
            }
            for s in &streams[..nctx] {
                rans4_encode_with_hist::<12>(s, 244, &mut blk, &mut scratch, None, None);
            }
            for _ in 0..4 {
                rans4_encode_with_hist::<10>(&[], 64, &mut blk, &mut scratch, None, None);
            }
            rans4_encode_with_hist::<10>(&[], 48, &mut blk, &mut scratch, None, None);
            rans4_encode_with_hist::<10>(&[], 48, &mut blk, &mut scratch, None, None);
            blk
        };

        let mut map8 = [0u8; 256];
        map8[b'A' as usize] = 5;
        map8[b'B' as usize] = 2;
        let b0 = build_block(0x87, Some(&map8), 8, &[&[1], &[], &[], &[], &[], &[9], &[], &[]]);
        // In block 1, pos=8 has prev='B' -> map8['B']=2, pos=11 has prev='A' -> map8['A']=5.
        let b1 = build_block(0xC0, None, 8, &[&[], &[], &[1], &[], &[], &[9], &[], &[]]);
        let mut chunk = vec![0u8];
        for b in [&b0, &b1] {
            put_u32(&mut chunk, 8);
            chunk.push(1);
            put_u32(&mut chunk, b.len() as u32);
            chunk.extend_from_slice(b);
        }
        let mut out = vec![MaybeUninit::<u8>::uninit(); 16];
        decompress_chunk(&chunk, &mut out, &mut DecompressScratch::new()).unwrap();
        let got: Vec<u8> = out.iter().map(|d| unsafe { d.assume_init() }).collect();
        assert_eq!(&got, b"AAABBBBBAAABBBBB");

        // Corrupt cases: unknown header, sticky with empty history, truncated map, bad counts.
        let wrap1 = |blk: Vec<u8>| -> Vec<u8> {
            let mut c = vec![0u8];
            put_u32(&mut c, 8);
            c.push(1);
            put_u32(&mut c, blk.len() as u32);
            c.extend_from_slice(&blk);
            c
        };
        let mut trunc_map = b0.clone();
        trunc_map.truncate(25);
        for (name, bad) in [
            ("sticky with empty hist", wrap1(b1.clone())),
            ("bad header 0x42", wrap1(build_block(0x42, None, 4, &[&[1], &[9], &[], &[]]))),
            ("truncated KL map", wrap1(trunc_map)),
            (
                "perturbed ctx counts",
                wrap1(build_block(0x87, Some(&map8), 8, &[&[], &[1], &[], &[], &[], &[9], &[], &[]])),
            ),
        ] {
            let mut dst = vec![MaybeUninit::<u8>::uninit(); 8];
            assert!(
                decompress_chunk(&bad, &mut dst, &mut DecompressScratch::new()).is_err(),
                "{name} must be rejected"
            );
        }
    }

    #[test]
    fn pos_sub_stride_roundtrips_and_rejects_corrupt() {
        // Synthesize 16-bit LE strided image-like data (256 rows x 256 pixels, stride = 512 B)
        // with periodic exact row-copy anchors (locking `rep0 = 512`) and smooth 2D pixels
        // whose row deltas `d = c - src[p - 512]` strongly depend on `(pos & 1)` and `prev >> 3`.
        let mut src = Vec::with_capacity(256 * 512);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u8 = || -> u8 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 24) as u8
        };
        let mut row0 = vec![0u8; 512];
        for i in 0..256usize {
            let v: u16 = ((i as u16).wrapping_mul(173)).wrapping_add((next_u8() as u16) & 0x3F);
            let b = v.to_le_bytes();
            row0[2 * i] = b[0];
            row0[2 * i + 1] = b[1];
        }
        src.extend_from_slice(&row0);
        for _row in 1..256usize {
            let prev_row_start = src.len() - 512;
            for col in 0..256usize {
                if (col & 15) < 4 {
                    // Exact 8-byte copy from `src[p - 512]` so LZ77 reliably picks `rep0 = 512`.
                    let b0 = src[prev_row_start + 2 * col];
                    let b1 = src[prev_row_start + 2 * col + 1];
                    src.push(b0);
                    src.push(b1);
                } else {
                    let lo0 = src[prev_row_start + 2 * col];
                    let hi0 = src[prev_row_start + 2 * col + 1];
                    let prev_hi = *src.last().unwrap_or(&0);
                    let r = next_u8();
                    let lo_delta = ((prev_hi >> 3) & 0x0F).wrapping_add(r & 3);
                    let new_lo = lo0.wrapping_add(lo_delta);
                    let hi_delta = ((new_lo >> 3) & 0x07).wrapping_add(r >> 7);
                    let new_hi = hi0.wrapping_add(hi_delta);
                    src.push(new_lo);
                    src.push(new_hi);
                }
            }
        }

        for level in [6, 7] {
            let comp = compress(&src, level, 1);
            assert_eq!(&comp[..2], b"UL");
            assert_eq!(comp[3] & 1, 0, "expected compressed UL (not stored) at level {level}");
            assert_eq!((comp[3] >> 1) & 0x0F, 0, "expected repr_id == 0 at level {level}");
            let dec = decompress(&comp, 1).unwrap();
            assert_eq!(dec, src, "pos_sub roundtrip mismatch at level {level}");

            let mut chunk = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&src, level, false, &mut chunk, &mut st, &mut Vec::new());
            let mut cdec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&chunk, &mut cdec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = cdec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, src, "chunk roundtrip mismatch at level {level}");

            let mut p = 1usize;
            if chunk[0] & 1 != 0 {
                let nsegs = get_u32(&chunk[p..]) as usize;
                p += 4 + nsegs.div_ceil(8);
            }
            let mut saw_lit4 = false;
            while p < chunk.len() {
                let blen = get_u32(&chunk[p..]) as usize;
                let bmode = chunk[p + 4];
                p += 5;
                if bmode == 0 {
                    p += blen;
                    continue;
                }
                let csize = get_u32(&chunk[p..]) as usize;
                let flags = chunk[p + 4];
                if (flags & 7) == 4 {
                    let sub_cfg = (flags >> 5) & 3;
                    assert!(sub_cfg <= POS_SUB_MAX_CFG, "unexpected sub_cfg {sub_cfg}");
                    saw_lit4 = true;
                }
                p += 4 + csize;
            }
            assert!(saw_lit4, "expected at least one lit_mode == 4 block at level {level}");
        }

        // Exercise all 4 sub_cfg variants (0..=3) directly via 1-block chunks (plus rep0 anchor).
        let anchor = b"0123456789ABCDEF";
        let payload: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(11) ^ 0x3D).collect();
        let mut expected = Vec::with_capacity(anchor.len() + payload.len());
        expected.extend_from_slice(anchor);
        expected.extend_from_slice(&payload);
        for cfg in 0..=POS_SUB_MAX_CFG {
            let (nctx, pos_mask, pos_sh, prev_sh) = pos_sub_params(cfg);
            let mut lits = Vec::with_capacity(expected.len());
            let mut ctxs = Vec::with_capacity(expected.len());
            for (pos, &b) in expected.iter().enumerate() {
                let prev = if pos > 0 { expected[pos - 1] } else { 0 };
                let ctx = ((pos & pos_mask) << pos_sh) | ((prev as usize) >> prev_sh);
                lits.push(b.wrapping_sub(prev));
                ctxs.push(ctx as u8);
            }
            let mut blk = Vec::new();
            blk.push(4 | (cfg << 5)); // lit_mode = 4, sub_cfg = cfg, has_align4 = false
            put_varint_u32(&mut blk, expected.len() as u32); // n_lits
            put_varint_u32(&mut blk, 0); // n_seqs
            let mut rsc = Vec::new();
            let mut csc = Rans2CtxScratch::new();
            rans::encode_ctx::<10, false>(&lits, &ctxs, nctx, &mut blk, &mut rsc, &mut csc, None, None);

            let mut chunk = Vec::new();
            chunk.push(0); // chunk_flags
            put_u32(&mut chunk, expected.len() as u32); // blk_len
            chunk.push(1); // compressed block
            put_u32(&mut chunk, blk.len() as u32);
            chunk.extend_from_slice(&blk);

            let mut dst = vec![MaybeUninit::<u8>::uninit(); expected.len()];
            decompress_chunk(&chunk, &mut dst, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dst.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, expected, "cfg={cfg} minimal roundtrip mismatch");
        }

        // Corrupt tests: non-zero sub_cfg on lit_mode != 4, and invalid high_prec nctx == 64 on lit_mode 4.
        let make_flag_chunk = |flags: u8| -> Vec<u8> {
            let mut blk = Vec::new();
            blk.push(flags);
            put_varint_u32(&mut blk, 16); // n_lits
            put_varint_u32(&mut blk, 0); // n_seqs
            let mut chunk = Vec::new();
            chunk.push(0); // chunk_flags
            put_u32(&mut chunk, 16); // blk_len
            chunk.push(1); // compressed block
            put_u32(&mut chunk, blk.len() as u32);
            chunk.extend_from_slice(&blk);
            chunk
        };

        let mut dst = vec![MaybeUninit::<u8>::uninit(); 16];
        let mut sc = DecompressScratch::new();
        for bad_flags in [0x20u8 | 0, 0x40 | 2, 0x80 | 0x20 | 0] {
            let err = decompress_chunk(&make_flag_chunk(bad_flags), &mut dst, &mut sc).unwrap_err();
            assert!(
                matches!(err, Error::CorruptStream(ref m) if m == "unknown block flags"),
                "unexpected error for flags={bad_flags:#x}: {err}"
            );
        }
        let err_hp64 =
            decompress_chunk(&make_flag_chunk(0x80u8 | (3 << 5) | 4), &mut dst, &mut sc)
                .unwrap_err();
        assert!(
            matches!(err_hp64, Error::CorruptStream(ref m) if m == "corrupt high-precision literal context count"),
            "unexpected error for high_prec sub_cfg=3: {err_hp64}"
        );
    }

    #[test]
    fn block_align4_and_varint_roundtrip_and_corrupt() {
        let inspect_align4 = |chunk: &[u8]| -> (usize, usize) {
            let mut p = 1usize;
            if chunk[0] & 1 != 0 {
                let nsegs = get_u32(&chunk[p..]) as usize;
                p += 4 + nsegs.div_ceil(8);
            }
            let mut a4_on = 0usize;
            let mut a4_off = 0usize;
            while p < chunk.len() {
                let blen = get_u32(&chunk[p..]) as usize;
                let bmode = chunk[p + 4];
                p += 5;
                if bmode == 0 {
                    p += blen;
                    continue;
                }
                let csize = get_u32(&chunk[p..]) as usize;
                let flags = chunk[p + 4];
                if (flags & 8) != 0 {
                    a4_on += 1;
                } else {
                    a4_off += 1;
                }
                p += 4 + csize;
            }
            (a4_on, a4_off)
        };

        // 1. Non-aligned text (~300 KiB): L6 & L7 roundtrip and disable align4 (`has_align4 == false`).
        let text_src = words(300 * 1024, 99);
        for level in [6, 7] {
            let mut chunk = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&text_src, level, false, &mut chunk, &mut st, &mut Vec::new());
            let mut dec = vec![MaybeUninit::new(0u8); text_src.len()];
            decompress_chunk(&chunk, &mut dec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, text_src, "text roundtrip mismatch L{level}");
            let (on, off) = inspect_align4(&chunk);
            assert!(off > 0 && on == 0, "expected align4 disabled on text L{level}, got on={on}, off={off}");
        }

        // 2. Strongly 16-byte-aligned records (>= 128 new-offset matches with `off % 16 == 0`
        //    and `off >= 32`): L6 & L7 roundtrip and enable `has_align4 == true`.
        let mut aligned = Vec::with_capacity(200 * 1024);
        let mut s = 0x1357_2468_ABCD_EF01u64;
        let mut next_u8 = || -> u8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 24) as u8
        };
        const N_POOL: usize = 48;
        let mut pool: Vec<[u8; 16]> = Vec::with_capacity(N_POOL);
        for _ in 0..N_POOL {
            let mut rec = [0u8; 16];
            for b in &mut rec {
                *b = next_u8();
            }
            pool.push(rec);
            aligned.extend_from_slice(&rec);
        }
        // Vary the filler length across 16/32/48 bytes so every copy from `pool` lands at a
        // fresh distance `off % 16 == 0` (`eb >= 4`, `(ev & 15) == 15`) outside `rep[0..4]`.
        for step in 0..2400usize {
            let gap = ((step % 3) + 1) * 16;
            for _ in 0..gap {
                aligned.push(next_u8());
            }
            let rec = pool[(step * 17 + (step / N_POOL) * 5) % N_POOL];
            aligned.extend_from_slice(&rec);
        }
        for level in [6, 7] {
            let mut chunk = Vec::new();
            let mut st = WorkerEncState::for_level(level);
            compress_chunk_dispatch(&aligned, level, false, &mut chunk, &mut st, &mut Vec::new());
            let mut dec = vec![MaybeUninit::new(0u8); aligned.len()];
            decompress_chunk(&chunk, &mut dec, &mut DecompressScratch::new()).unwrap();
            let got: Vec<u8> = dec.iter().map(|d| unsafe { d.assume_init() }).collect();
            assert_eq!(got, aligned, "aligned roundtrip mismatch L{level}");
            let (on, _) = inspect_align4(&chunk);
            assert!(on > 0, "expected align4 enabled on 16-byte-aligned records at L{level}");
        }

        // 3. Corrupt varints and n_seqs==0 flag/size guards.
        let wrap_blk = |blk_len: u32, blk: &[u8]| -> Vec<u8> {
            let mut c = Vec::new();
            c.push(0);
            put_u32(&mut c, blk_len);
            c.push(1);
            put_u32(&mut c, blk.len() as u32);
            c.extend_from_slice(blk);
            c
        };
        let mut sc = DecompressScratch::new();
        let mut dst16 = vec![MaybeUninit::<u8>::uninit(); 16];

        assert!(decompress_chunk(&wrap_blk(16, &[0, 0x80]), &mut dst16, &mut sc).is_err());
        assert!(decompress_chunk(
            &wrap_blk(16, &[0, 0x80, 0x80, 0x80, 0x80, 0x10]),
            &mut dst16,
            &mut sc
        )
        .is_err());
        for bad_flags in [8u8, 16u8] {
            let mut blk = vec![bad_flags];
            put_varint_u32(&mut blk, 16);
            put_varint_u32(&mut blk, 0);
            assert!(decompress_chunk(&wrap_blk(16, &blk), &mut dst16, &mut sc).is_err());
        }
        // Valid n_seqs == 0 block + 1 trailing byte must be rejected.
        let mut lit_only_extra = vec![0u8];
        put_varint_u32(&mut lit_only_extra, 16);
        put_varint_u32(&mut lit_only_extra, 0);
        let mut rsc = Vec::new();
        rans4_encode::<11>(&[b'Z'; 16], 256, &mut lit_only_extra, &mut rsc);
        lit_only_extra.push(0xAA);
        let err_tail = decompress_chunk(&wrap_blk(16, &lit_only_extra), &mut dst16, &mut sc).unwrap_err();
        assert!(
            matches!(err_tail, Error::CorruptStream(ref m) if m == "corrupt literal-only block size"),
            "unexpected error for trailing byte: {err_tail}"
        );
    }

    #[test]
    fn roundtrip_all_levels_and_edge_cases() {
        // Empty input
        let empty = compress(&[], 6, 1);
        assert_eq!(decompress(&empty, 1).unwrap(), Vec::<u8>::new());

        // Small incompressible
        let tiny = b"hello world";
        let ct = compress(tiny, 3, 1);
        assert_eq!(decompress(&ct, 1).unwrap(), tiny);

        // Repetitive + mixed text across all levels 1..=9
        let mut sample = Vec::with_capacity(128 * 1024);
        for i in 0..2048u32 {
            sample.extend_from_slice(b"The quick brown fox jumps over the lazy dog. ");
            sample.extend_from_slice(&i.to_le_bytes());
            if i % 16 == 0 {
                sample.extend_from_slice(&[0xAA; 64]);
            }
        }
        for lvl in 1..=9 {
            let enc = compress(&sample, lvl, 2);
            let dec = decompress(&enc, 2).unwrap();
            assert_eq!(dec, sample, "roundtrip failed at level {}", lvl);
        }
    }

    #[test]
    fn small_hash_tables_roundtrip() {
        let motif = b"small block with repeated text and a changing suffix ";
        for len in [8, 9, 10, 15, 16, 16_383, 16_384, 16_385, 65_536, 262_144] {
            let src: Vec<_> = (0..len)
                .map(|i| motif[i % motif.len()] ^ ((i % 157 == 0) as u8))
                .collect();
            for level in 1..=4 {
                let encoded = compress(&src, level, 1);
                assert_eq!(decompress(&encoded, 1).unwrap(), src, "level {level}, length {len}");
            }
        }

        // At level 2 the RLE match starts with eight or nine remaining bytes.
        // Its interior position cannot be used for an eight-byte hash load.
        for len in [9, 10] {
            let src = vec![b'x'; len];
            let encoded = compress(&src, 2, 1);
            assert_eq!(decompress(&encoded, 1).unwrap(), src);
        }
    }

    #[test]
    fn bcj_x86_roundtrip() {
        let mut buf = vec![0x90u8; 65536];
        for i in (0..65000).step_by(17) {
            buf[i] = if (i & 1) == 0 { 0xE8 } else { 0xE9 };
            let rel = (i * i % 512) as i32 * 64 - i as i32;
            buf[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
        }
        assert!(should_use_bcj_x86(&buf));
        assert!(!should_use_bcj_x86(&buf[..32767]), "too short");
        // The calls of an object file wait for the linker: a filter only breaks their repeats.
        let mut object = buf.clone();
        for i in (0..65000).step_by(17) {
            object[i + 1..i + 5].fill(0);
        }
        assert!(!should_use_bcj_x86(&object));
        let orig = buf.clone();
        bcj_x86_encode(&mut buf);
        assert_ne!(buf, orig);
        bcj_x86_decode(&mut buf);
        assert_eq!(buf, orig);
    }

    #[test]
    fn normalize_freqs_stack_kl_invariants() {
        // Case 1: sum < M (many active symbols)
        let mut counts = [0u32; 256];
        for (i, c) in counts.iter_mut().enumerate().take(200) {
            *c = ((i * i) % 97 + 1) as u32;
        }
        let mut freqs = [0u16; 256];
        let (act, _) = rans::normalize_freqs::<10>(&counts, &mut freqs);
        assert_eq!(act, 200);
        let sum: u32 = freqs.iter().map(|&f| f as u32).sum();
        assert_eq!(sum, 1024);
        for i in 0..256 {
            assert_eq!(freqs[i] > 0, counts[i] > 0);
        }

        // Case 2: sum > M (one dominant symbol + 255 rare symbols clamped to 1)
        let mut counts2 = [1u32; 256];
        counts2[0] = 100_000;
        let mut freqs2 = [0u16; 256];
        let (act2, _) = rans::normalize_freqs::<10>(&counts2, &mut freqs2);
        assert_eq!(act2, 256);
        let sum2: u32 = freqs2.iter().map(|&f| f as u32).sum();
        assert_eq!(sum2, 1024);
        assert_eq!(freqs2[0], 1024 - 255);
        assert!(freqs2[1..].iter().all(|&f| f == 1));

        // Case 3: single active symbol and empty
        let mut counts3 = [0u32; 64];
        counts3[42] = 77;
        let mut freqs3 = [0u16; 64];
        assert_eq!(rans::normalize_freqs::<12>(&counts3, &mut freqs3), (1, 42));
        assert_eq!(freqs3[42], 4096);
        let zeros = [0u32; 64];
        assert_eq!(rans::normalize_freqs::<12>(&zeros, &mut freqs3), (0, 0));
    }

    #[test]
    fn small_offset_periodic_matches_and_rans_edge_lengths() {
        // Exercise copy_match for every small offset 1..=15 (including pshufb + tail)
        // and multi-chunk roundtrip via compress_owned.
        let mut data = Vec::with_capacity(64 * 1024);
        for off in 1..=15usize {
            // Prefix so dst - dst_base >= 16 on most repetitions, plus early start for off=1
            let pat: Vec<u8> = (0..off).map(|i| ((off * 17 + i * 31 + 5) & 0xFF) as u8).collect();
            for _ in 0..40 {
                data.extend_from_slice(&pat);
            }
            data.push(0xFF ^ (off as u8));
        }
        // Add varied lengths and offsets > 32
        for k in 0..512u32 {
            data.extend_from_slice(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789----");
            data.extend_from_slice(&k.to_le_bytes());
        }
        // End the buffer with a periodic off=20 match of len=60 right up to blk_end (avail == len < len+16, len > off)
        let tail_pat = b"0123456789abcdefghij";
        for _ in 0..4 {
            data.extend_from_slice(tail_pat);
        }
        for lvl in [1, 3, 4, 9] {
            let enc = compress_owned(data.clone(), lvl, 1);
            let dec = decompress(&enc, 1).unwrap();
            assert_eq!(dec, data, "small-offset roundtrip failed at level {lvl}");
        }

        // Exercise rans4_encode / rans4_decode across all edge lengths 0..=64
        let mut scratch = Vec::new();
        let mut tab = RansDecTable::<11>::new();
        for len in 0..=64usize {
            let src: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) % 23) as u8).collect();
            let mut enc = Vec::new();
            rans4_encode::<11>(&src, 256, &mut enc, &mut scratch);
            let mut pos = 0;
            let mut dst = vec![0u8; len];
            assert!(
                rans4_decode::<11>(&enc, &mut pos, &mut dst, len, 256, &mut tab),
                "rans4_decode failed for len={len}"
            );
            assert_eq!(pos, enc.len());
            assert_eq!(dst, src);
        }
    }

    /// Hand-made blocks with raw literals and order-0 tokens, against a byte-by-byte model.
    mod seq_blocks {
        use super::*;

        #[derive(Clone, Copy, Debug)]
        enum Kind {
            /// Offset, length.
            New(u32, u32),
            /// Repeat index, length.
            Rep(usize, u32),
            Short,
        }
        use Kind::{New, Rep, Short};

        /// The streams of one block, which follows `start` stored bytes in its chunk, and the
        /// output they stand for.
        struct Streams {
            start: usize,
            out: Vec<u8>,
            rep: [u32; 4],
            toks: Vec<u8>,
            lits: Vec<u8>,
            offs: [Vec<u8>; 4],
            ell: Vec<u8>,
            eml: Vec<u8>,
            eb: Vec<u8>,
            eb_bits: usize,
            last_ll: u32,
            rng: u64,
            /// Where each literal and each token stands in the output.
            lit_at: Vec<usize>,
            tok_at: Vec<usize>,
            /// The newest offset at each literal.
            lit_rep0: Vec<u32>,
            /// Extra bits in order: value, width, whether they belong to an offset.
            fields: Vec<(u32, u32, bool)>,
        }

        /// How a block codes its literals and tokens.
        #[derive(Clone, Copy, Debug)]
        struct Layout {
            lit_mode: u8,
            /// Sub-configuration of mode 4; in mode 2, 1 for order-2 clusters.
            sub: u8,
            high_prec: bool,
            /// 0: order 0, 1: by position, 2: by the previous byte.
            tok_mode: u8,
            align4: bool,
        }

        /// The layouts of [`decode_block_loop`] but those with raw literals and those with
        /// 11-bit tables.
        fn layouts() -> Vec<Layout> {
            let mut all = Vec::new();
            for (lit_mode, sub, high_prec) in [
                (1, 0, false), (2, 0, false), (2, 0, true), (2, 1, false), (2, 1, true),
                (3, 0, false), (3, 0, true), (4, 0, false), (4, 0, true), (4, 1, false),
                (4, 2, false), (4, 3, false), (5, 0, false), (6, 0, false), (6, 0, true),
            ] {
                for tok_mode in 0..if lit_mode == 4 { 2 } else { 3 } {
                    for align4 in [false, true] {
                        all.push(Layout { lit_mode, sub, high_prec, tok_mode, align4 });
                    }
                }
            }
            all
        }

        impl Streams {
            fn new(start: usize, seed: u64) -> Self {
                Self {
                    start,
                    out: noise(start, seed | 1, 0),
                    rep: [1, 4, 8, 16],
                    toks: Vec::new(),
                    lits: Vec::new(),
                    offs: [const { Vec::new() }; 4],
                    ell: Vec::new(),
                    eml: Vec::new(),
                    eb: Vec::new(),
                    eb_bits: 0,
                    last_ll: 0,
                    rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    lit_at: Vec::new(),
                    tok_at: Vec::new(),
                    lit_rep0: Vec::new(),
                    fields: Vec::new(),
                }
            }

            /// Uniform in `0..n`.
            fn below(&mut self, n: u32) -> u32 {
                self.rng ^= self.rng << 13;
                self.rng ^= self.rng >> 7;
                self.rng ^= self.rng << 17;
                (((self.rng >> 32) * u64::from(n)) >> 32) as u32
            }

            /// Mostly small, sometimes up to `1 << max_bits`.
            fn skewed(&mut self, max_bits: u32) -> u32 {
                let bits = self.below(max_bits + 1).min(self.below(max_bits + 1));
                self.below(1 << bits)
            }

            fn bits(&mut self, v: u32, n: u32) {
                self.fields.push((v, n, false));
                for i in 0..n {
                    if self.eb_bits.is_multiple_of(8) {
                        self.eb.push(0);
                    }
                    *self.eb.last_mut().unwrap() |= ((v >> i & 1) as u8) << (self.eb_bits % 8);
                    self.eb_bits += 1;
                }
            }

            fn literals(&mut self, n: u32) {
                for _ in 0..n {
                    let b = self.below(256) as u8;
                    self.lit_at.push(self.out.len());
                    self.lit_rep0.push(self.rep[0]);
                    self.lits.push(b);
                    self.out.push(b);
                }
            }

            /// The slot of an escaped length; its extra bits go to the stream.
            fn length_slot(&mut self, v: u32) -> u8 {
                let s = (0..48).rfind(|&s| LEN_TABLES.base[s] <= v).unwrap();
                self.bits(v - LEN_TABLES.base[s], u32::from(LEN_TABLES.ebits[s]));
                s as u8
            }

            /// One sequence. A match from outside the output stands for zeros.
            fn push(&mut self, ll: u32, m: Kind) {
                self.tok_at.push(self.out.len());
                self.literals(ll);
                let llc = ll.min(3) as u8;
                if ll >= 3 {
                    let s = self.length_slot(ll - 3);
                    self.ell.push(s);
                }
                let (otype, ml) = match m {
                    Short => {
                        self.toks.push(240 + llc);
                        self.copy(1);
                        return;
                    }
                    New(_, ml) => (4, ml),
                    Rep(t, ml) => (t as u8, ml),
                };
                let mlc = (ml - 2).min(11) as u8;
                self.toks.push(otype * 48 + mlc * 4 + llc);
                if mlc == 11 {
                    let s = self.length_slot(ml - 13);
                    self.eml.push(s);
                }
                match m {
                    New(off, _) => {
                        // Offset 0 is `1 << 32`: slot 63 with all its bits set.
                        let v = off.wrapping_sub(1);
                        let s = (0..64).rfind(|&s| OFF_TABLES[s].base - 1 <= v).unwrap();
                        self.offs[usize::from(mlc.min(3))].push(s as u8);
                        self.bits(off.wrapping_sub(OFF_TABLES[s].base), OFF_TABLES[s].ebits);
                        self.fields.last_mut().unwrap().2 = true;
                        self.rep = [off, self.rep[0], self.rep[1], self.rep[2]];
                    }
                    Rep(t, _) => self.rep[..=t].rotate_right(1),
                    Short => {}
                }
                self.copy(ml);
            }

            fn copy(&mut self, len: u32) {
                for _ in 0..len {
                    let from = self.out.len().checked_sub(self.rep[0] as usize);
                    self.out.push(from.and_then(|i| self.out.get(i).copied()).unwrap_or(0));
                }
            }

            /// A sequence of random shape, valid here, with offsets up to `max_off`.
            fn push_random(&mut self, max_off: usize) {
                let mut ll = self.skewed(9);
                if self.out.is_empty() {
                    ll += 1;
                }
                let at = self.out.len() + ll as usize;
                let ml = 2 + self.skewed(9);
                let t = self.below(4) as usize;
                let m = match self.below(8) {
                    0 if self.rep[0] as usize <= at => Short,
                    1 | 2 if self.rep[t] as usize <= at => Rep(t, ml),
                    _ => {
                        let max = at.min(max_off) as u32;
                        let bits = self.below(max.ilog2() + 1);
                        New(1 + self.below(max.min(2 << bits)), ml)
                    }
                };
                self.push(ll, m);
            }

            fn finish(&mut self, last_ll: u32) {
                self.literals(last_ll);
                self.last_ll = last_ll;
            }

            /// The block as a chunk; `len` is the length its header claims.
            fn chunk_claiming(&self, len: usize) -> Vec<u8> {
                let mut blk = vec![0u8];
                let [o0, o1, o2, o3] = &self.offs;
                for n in [&self.lits, &self.toks, o0, o1, o2, o3] {
                    put_varint_u32(&mut blk, n.len() as u32);
                }
                put_varint_u32(&mut blk, self.last_ll);
                for n in [&self.ell, &self.eml, &self.eb] {
                    put_varint_u32(&mut blk, n.len() as u32);
                }
                let mut tmp = Vec::new();
                rans4_encode::<11>(&self.lits, 256, &mut blk, &mut tmp);
                rans4_encode::<12>(&self.toks, 244, &mut blk, &mut tmp);
                for slots in &self.offs {
                    rans4_encode::<10>(slots, 64, &mut blk, &mut tmp);
                }
                rans4_encode::<10>(&self.ell, 48, &mut blk, &mut tmp);
                rans4_encode::<10>(&self.eml, 48, &mut blk, &mut tmp);
                blk.extend_from_slice(&self.eb);
                self.framed(&blk, len)
            }

            /// The chunk of the stored bytes and the block `blk`, whose header claims `len`.
            fn framed(&self, blk: &[u8], len: usize) -> Vec<u8> {
                let mut chunk = vec![0u8];
                if self.start > 0 {
                    put_u32(&mut chunk, self.start as u32);
                    chunk.push(0);
                    chunk.extend_from_slice(&self.out[..self.start]);
                }
                put_u32(&mut chunk, len as u32);
                chunk.push(1);
                put_u32(&mut chunk, blk.len() as u32);
                chunk.extend_from_slice(blk);
                chunk
            }

            fn chunk(&self) -> Vec<u8> {
                self.chunk_claiming(self.out.len() - self.start)
            }

            /// The output byte `k` before position `at`, 0 from before the start.
            fn before(&self, at: usize, k: usize) -> u8 {
                at.checked_sub(k).map_or(0, |i| self.out[i])
            }

            /// The literals coded in the context mode of `l`: map, tables and payload.
            fn put_literals(&self, l: Layout, blk: &mut Vec<u8>) {
                let is_sub = matches!(l.lit_mode, 1 | 3 | 4);
                let places = self.lits.iter().zip(&self.lit_at).zip(&self.lit_rep0);
                let syms: Vec<u8> = places
                    .map(|((&b, &at), &r0)| {
                        b.wrapping_sub(if is_sub { self.before(at, r0 as usize) } else { 0 })
                    })
                    .collect();
                let mut tmp = Vec::new();
                if l.lit_mode == 1 {
                    return rans4_encode::<11>(&syms, 256, blk, &mut tmp);
                }
                const TOP: [u8; 3] = [200, 7, 90];
                let o2: [u8; 1024] = core::array::from_fn(|i| ((i * 7) >> 3) as u8 & 15);
                let nctx = match (l.lit_mode, l.sub) {
                    (2 | 3, 0) => {
                        blk.push(3);
                        blk.extend_from_slice(&TOP);
                        4
                    }
                    (2, _) => {
                        blk.push(0xC2);
                        pack_kl_o2_map(&o2, 16, blk);
                        16
                    }
                    (4, cfg) => pos_sub_params(cfg).0,
                    (5, _) => 32,
                    _ => {
                        blk.push(5);
                        8
                    }
                };
                let ctx_of = |&at: &usize| {
                    let (prev, prev2) = (self.before(at, 1), self.before(at, 2));
                    match (l.lit_mode, l.sub) {
                        (2 | 3, 0) => TOP.iter().position(|&b| b == prev).unwrap_or(3) as u8,
                        (2, _) => {
                            let class = usize::from(PREV2_CLS4[usize::from(prev2)]);
                            o2[(class << 8) | usize::from(prev)]
                        }
                        (4, cfg) => {
                            let (_, mask, sh, prev_sh) = pos_sub_params(cfg);
                            ((at & mask) << sh) as u8 | (prev >> prev_sh)
                        }
                        (5, _) => ((at & 3) << 3) as u8 | (prev >> 5),
                        _ => prev >> 5,
                    }
                };
                let ctxs: Vec<u8> = self.lit_at.iter().map(ctx_of).collect();
                let mut cs = rans::Rans2CtxScratch::new();
                if l.high_prec {
                    rans::rans2_ctx_encode::<12>(&syms, &ctxs, nctx, blk, &mut tmp, &mut cs);
                } else {
                    rans::rans2_ctx_encode::<10>(&syms, &ctxs, nctx, blk, &mut tmp, &mut cs);
                }
            }

            /// The block coded as `l` says, in its chunk.
            fn chunk_as(&self, l: Layout) -> Vec<u8> {
                // With `align4`, the low bits of the offsets have their own stream.
                let (mut a4, mut eb) = (Vec::new(), BitWriter::new());
                for &(v, n, of_offset) in &self.fields {
                    if l.align4 && of_offset && n >= 4 {
                        a4.push((v & 15) as u8);
                        eb.put(v >> 4, n - 4);
                    } else {
                        eb.put(v, n);
                    }
                }
                eb.flush();

                let mut blk = vec![
                    l.lit_mode
                        | (u8::from(l.align4) << 3)
                        | (u8::from(l.tok_mode == 1) << 4)
                        | (u8::from(l.tok_mode == 2) << 5)
                        | if l.lit_mode == 4 { l.sub << 5 } else { 0 }
                        | (u8::from(l.high_prec) << 7),
                ];
                let [o0, o1, o2, o3] = &self.offs;
                for n in [&self.lits, &self.toks, o0, o1, o2, o3] {
                    put_varint_u32(&mut blk, n.len() as u32);
                }
                if l.align4 {
                    put_varint_u32(&mut blk, a4.len() as u32);
                }
                put_varint_u32(&mut blk, self.last_ll);
                for n in [&self.ell, &self.eml, &eb.buf] {
                    put_varint_u32(&mut blk, n.len() as u32);
                }

                self.put_literals(l, &mut blk);
                let mut tmp = Vec::new();
                if l.tok_mode == 0 {
                    rans4_encode::<12>(&self.toks, 244, &mut blk, &mut tmp);
                } else {
                    let mut by_ctx = [const { Vec::new() }; 4];
                    for (&t, &at) in self.toks.iter().zip(&self.tok_at) {
                        let prev = usize::from(self.before(at, 1) >> 6);
                        by_ctx[if l.tok_mode == 1 { at & 3 } else { prev }].push(t);
                    }
                    if l.tok_mode == 2 {
                        blk.push(0);
                    }
                    for toks in &by_ctx[..3] {
                        put_varint_u32(&mut blk, toks.len() as u32);
                    }
                    for toks in &by_ctx {
                        rans4_encode::<12>(toks, 244, &mut blk, &mut tmp);
                    }
                }
                for slots in &self.offs {
                    rans4_encode::<10>(slots, 64, &mut blk, &mut tmp);
                }
                if l.align4 {
                    rans4_encode::<10>(&a4, 16, &mut blk, &mut tmp);
                }
                rans4_encode::<10>(&self.ell, 48, &mut blk, &mut tmp);
                rans4_encode::<10>(&self.eml, 48, &mut blk, &mut tmp);
                blk.extend_from_slice(&eb.buf);
                self.framed(&blk, self.out.len() - self.start)
            }

            fn decode_as(&self, l: Layout) -> Result<Vec<u8>> {
                decode_chunk(&self.chunk_as(l), self.out.len(), DecompressScratch::new())
            }

            fn decode(&self) -> Result<Vec<u8>> {
                decode_chunk(&self.chunk(), self.out.len(), DecompressScratch::new())
            }

            /// Checks the decoder against the model, and that the batch loop alone, given
            /// streams with exactly the padding it may read, takes every whole batch. That
            /// holds when the block ends with at least 64 bytes of literals.
            fn check(&self, what: &str) {
                assert!(self.decode().unwrap() == self.out, "{what}: output differs");
                #[cfg(target_arch = "x86_64")]
                {
                    let padded = |s: &[u8], pad: usize| [s, &vec![0u8; pad]].concat();
                    let lits = padded(&self.lits, 528);
                    let offs = self.offs.each_ref().map(|s| padded(s, 32));
                    let (ell, eml) = (padded(&self.ell, 32), padded(&self.eml, 32));
                    let mut dst = padded(&self.out[..self.start], self.out.len() - self.start);
                    let range = dst.as_mut_ptr_range();
                    let mut st = seq_batch::State {
                        seqs_rem: self.toks.len(),
                        tp: self.toks.as_ptr(),
                        lp: lits.as_ptr(),
                        ell_p: ell.as_ptr(),
                        eml_p: eml.as_ptr(),
                        osp: offs.each_ref().map(|s| s.as_ptr()),
                        br_p: self.eb.as_ptr(),
                        bit_pos: 0,
                        op: range.start.wrapping_add(self.start),
                        rep: [1, 4, 8, 16],
                    };
                    let lim = seq_batch::Limits {
                        dst: range.start,
                        blk_end: range.end,
                        lp_end: lits[self.lits.len()..].as_ptr(),
                        ell_end: ell[self.ell.len()..].as_ptr(),
                        eml_end: eml[self.eml.len()..].as_ptr(),
                        osp_end: core::array::from_fn(|i| offs[i][self.offs[i].len()..].as_ptr()),
                        br_end: self.eb.as_ptr_range().end,
                    };
                    // SAFETY: the streams come from the model, padded as the contract asks.
                    unsafe { seq_batch::decode(&mut st, &lim) };
                    assert_eq!(st.seqs_rem, self.toks.len() % seq_batch::BATCH, "{what}");
                    let done = st.op as usize - range.start as usize;
                    assert!(dst[..done] == self.out[..done], "{what}: batches differ");
                    if st.seqs_rem == 0 {
                        assert_eq!(done, self.out.len() - self.last_ll as usize, "{what}");
                        assert_eq!(st.rep, self.rep, "{what}");
                        let ends = [st.ell_p, st.eml_p, st.osp[0], st.osp[1], st.osp[2], st.osp[3]];
                        let [o0, o1, o2, o3] = lim.osp_end;
                        assert_eq!(ends, [lim.ell_end, lim.eml_end, o0, o1, o2, o3], "{what}");
                        let left = lim.br_end as usize - st.br_p as usize;
                        let left = 8 * left - st.bit_pos as usize;
                        assert_eq!(left, 8 * self.eb.len() - self.eb_bits, "{what}");
                    }
                }
            }
        }

        #[test]
        fn near_offsets_and_short_lengths() {
            // Every offset below 40 with every match length up to 80 and a few long ones.
            let mut s = Streams::new(4096, 1);
            for off in 1..=40 {
                for ml in (2..=80).chain([254, 255, 256, 257, 300, 1000]) {
                    s.push((off + ml) % 21, New(off, ml));
                }
            }
            s.finish(64);
            s.check("off 1..=40");
            // Every literal length up to 80 and a few long ones, before near and far matches.
            let mut s = Streams::new(4096, 2);
            for ll in (0..=80).chain([254, 255, 256, 257, 300, 5000]) {
                for off in [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 4096] {
                    s.push(ll, New(off, 2 + (ll * 7 + off) % 70));
                }
            }
            s.finish(64);
            s.check("ll 0..=80");
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn near_copies_stay_in_their_range() {
            for off in 1..16usize {
                for len in 1..=200usize {
                    let mut buf = noise(16 + 240, 7, 0);
                    let mut want = buf.clone();
                    for i in 16..16 + len {
                        want[i] = want[i - off];
                    }
                    // SAFETY: 16 bytes before and 240 bytes after the destination.
                    unsafe { copy_match_near(buf.as_mut_ptr().add(16), off, len) };
                    assert_eq!(buf[..16 + len], want[..16 + len], "off {off} len {len}");
                    let end = 16 + len.next_multiple_of(8).max(16);
                    assert_eq!(buf[end..], want[end..], "off {off} len {len}: writes past");
                }
            }
        }

        #[test]
        fn random_sequences() {
            let rounds = if cfg!(miri) { 6 } else { 400 };
            for seed in 0..rounds {
                // Offsets back to the start of the chunk, often in the output of the batch.
                let start = [0, 1, 20, 500, 3000][seed as usize % 5];
                let mut s = Streams::new(start, seed);
                let n = 1 + s.below(if seed % 2 == 0 { 700 } else { 130 });
                for _ in 0..n {
                    s.push_random(usize::MAX);
                }
                let last = 64 + s.below(100);
                s.finish(last);
                s.check(&format!("seed {seed}, start {start}"));
                // A block that may end with a match.
                let mut s = Streams::new(start, !seed);
                for _ in 0..n {
                    s.push_random(3000);
                }
                let last = s.skewed(7);
                s.finish(last);
                assert!(s.decode().unwrap() == s.out, "seed {seed}, start {start}: end");
            }
        }

        #[test]
        fn any_number_of_extra_bits() {
            // Extra bits of (literal length, match length, offset): up to 61 in one sequence.
            let mut widths = Vec::new();
            for total in 0..=45u32 {
                for (max_ml, max_off) in [(12, 21), (7, 9), (12, 15)] {
                    let off = total.min(max_off);
                    let ml = (total - off).min(max_ml);
                    if total - off - ml <= 12 {
                        widths.push((total - off - ml, ml, off));
                    }
                }
            }
            widths.extend([(18, 18, 20), (20, 20, 21), (20, 0, 9), (0, 20, 1)]);
            if cfg!(miri) {
                widths.retain(|&(ll, ml, off)| ll < 4 && ml < 7 && off < 10);
            }
            let mut s = Streams::new(if cfg!(miri) { 1 << 12 } else { 1 << 23 }, 3);
            for (ll_bits, ml_bits, off_bits) in widths {
                let slot = |bits: u32, first: u32| match bits {
                    0 => 0,
                    _ => (first + 2 * bits) as usize,
                };
                let ll = 3 + LEN_TABLES.base[slot(ll_bits, 6)];
                let ml = 13 + LEN_TABLES.base[slot(ml_bits, 7)];
                let off = OFF_TABLES[slot(off_bits, 2)].base;
                // All extra bits set, then none, at changing bit positions.
                let ones = |bits: u32| (1u32 << bits) - 1;
                s.push(ll + ones(ll_bits), New(off + ones(off_bits), ml + ones(ml_bits)));
                for _ in 0..s.below(9) {
                    s.push_random(4000);
                }
                s.push(ll, New(off, ml));
                let near = 1 + s.below(7);
                s.push(near % 3, New(near, 2));
            }
            s.finish(64);
            s.check("extra bits");
        }

        /// The loop for context literals, in every layout, against the byte-by-byte model.
        #[test]
        fn every_layout_matches_the_model() {
            for seed in 0..if cfg!(miri) { 1 } else { 40 } {
                let start = [0, 1, 20, 500, 3000][seed as usize % 5];
                let mut s = Streams::new(start, 100 + seed);
                for _ in 0..=s.below(600) {
                    // Near offsets, far ones, records, and short repeats.
                    match s.below(4) {
                        0 => s.push_random(usize::MAX),
                        1 => s.push_random(40),
                        2 if s.out.len() >= 16 => {
                            let (ll, off) = (s.below(3), 4 * (1 + s.below(4)));
                            let ml = 2 + s.below(40);
                            s.push(ll, New(off, ml));
                        }
                        _ => {
                            let ll = 1 + s.below(4);
                            let short = s.rep[0] as usize <= s.out.len();
                            s.push(ll, if short { Short } else { New(1, 2) });
                        }
                    }
                }
                let last = if seed % 2 == 0 { 64 + s.below(100) } else { s.skewed(5) };
                s.finish(last);
                for l in layouts() {
                    assert!(s.decode_as(l).unwrap() == s.out, "seed {seed}, start {start}: {l:?}");
                }
            }
        }

        /// Every offset up to 40 with every match length up to 80, then repeats of it.
        #[test]
        fn every_layout_copies_near_and_far() {
            let mut s = Streams::new(4096, 21);
            for off in 1..=if cfg!(miri) { 3 } else { 40 } {
                for ml in (2..=80).chain([254, 255, 256, 257, 300]) {
                    s.push((off + ml) % 5, New(off, ml));
                    s.push(ml % 3, Rep(0, 2 + ml % 40));
                    s.push(off % 3, Short);
                    s.push(0, Rep((ml % 4) as usize, 2 + ml % 17));
                }
            }
            s.finish(64);
            for l in layouts() {
                assert!(s.decode_as(l).unwrap() == s.out, "{l:?}");
            }
        }

        /// All tokens select the same position context, including at a batch boundary.
        /// The other three streams have just their padding. A short repeat must use the
        /// offset from the previous token, including when its literals use that offset too.
        #[test]
        fn position_tokens_with_empty_neighbours() {
            let mut s = Streams::new(8192, 35);
            for i in 0..512 {
                let ll = i % 4;
                s.push(ll, New(4096 + i, 8 - ll));
                s.push(3, Short);
            }
            s.finish(0);
            for layout in layouts().into_iter().filter(|l| l.tok_mode == 1) {
                let mut chunk = s.chunk_as(layout);
                let decode = |bytes: &[u8]| decode_chunk(bytes, s.out.len(), DecompressScratch::new());
                assert!(decode(&chunk).unwrap() == s.out, "{layout:?}");
                // Cut one byte of extra bits and adjust the framing so the block is examined.
                chunk.pop();
                let size_at = 1 + 5 + s.start + 5;
                let size = (chunk.len() - size_at - 4) as u32;
                chunk[size_at..size_at + 4].copy_from_slice(&size.to_le_bytes());
                assert!(decode(&chunk).is_err(), "{layout:?}");
            }
        }

        #[test]
        fn every_layout_rejects_bad_streams() {
            for l in layouts() {
                for at in [0usize, 1, 31, 32, 33, 200, 255, 256, 399] {
                    for zero in [false, true] {
                        let mut s = Streams::new(300, 11);
                        for i in 0..400 {
                            if i == at {
                                // One past the start of the chunk, or 0, coded as `1 << 32`.
                                let past = s.out.len() as u32 + 1;
                                s.push(0, New(if zero { 0 } else { past }, 5));
                            }
                            s.push_random(300);
                        }
                        s.finish(100);
                        let e = s.decode_as(l).err().map(|e| e.to_string());
                        assert!(
                            e.as_ref().is_some_and(|e| e.contains("match out of bounds")),
                            "{l:?}, zero {zero} at {at}: {e:?}"
                        );
                    }
                }
                // Repeats, short or not, from before the start of the chunk.
                for (ll, m) in [(0, Short), (3, Rep(1, 4)), (3, Rep(2, 4)), (3, Rep(3, 4))] {
                    let mut s = Streams::new(0, 13);
                    s.push(ll, m);
                    for _ in 0..200 {
                        s.push_random(3);
                    }
                    s.finish(100);
                    assert!(s.decode_as(l).is_err(), "{l:?}: {m:?} from before the start");
                }
                // Streams that end one symbol, or half, too early.
                for part in 0..6 {
                    for half in [false, true] {
                        let mut s = Streams::new(300, 17);
                        for _ in 0..400 {
                            s.push_random(300);
                        }
                        s.finish(100);
                        let v = match part {
                            0 => &mut s.ell,
                            1 => &mut s.eml,
                            i => &mut s.offs[i - 2],
                        };
                        v.truncate(if half { v.len() / 2 } else { v.len() - 1 });
                        assert!(s.decode_as(l).is_err(), "{l:?}: short stream {part}, half {half}");
                    }
                }
            }
        }

        #[test]
        fn every_prefix() {
            let mut s = Streams::new(100, 5);
            for _ in 0..if cfg!(miri) { 70 } else { 330 } {
                s.push_random(100);
            }
            s.finish(70);
            let chunk = s.chunk();
            let mut sc = DecompressScratch::new();
            for stop in (1..=s.out.len()).step_by(if cfg!(miri) { 997 } else { 1 }) {
                let mut dst = vec![MaybeUninit::new(0u8); s.out.len()];
                let full = dst.len();
                // The buffer ends with the block that holds the last byte asked for.
                let dst = if stop <= s.start { &mut dst[..s.start] } else { &mut dst[..] };
                decompress_chunk_upto(&chunk, dst, &mut sc, stop, full, None).unwrap();
                // SAFETY: initialized above.
                let got = dst[..stop].iter().map(|b| unsafe { b.assume_init() });
                assert!(got.eq(s.out[..stop].iter().copied()), "prefix {stop}");
            }
        }

        #[test]
        fn bad_streams_are_rejected() {
            let build = |bad_at: usize, bad: &dyn Fn(&mut Streams)| {
                let mut s = Streams::new(300, 11);
                for i in 0..400 {
                    if i == bad_at {
                        bad(&mut s);
                    }
                    s.push_random(300);
                }
                s.finish(100);
                s
            };
            let ok = build(usize::MAX, &|_| ());
            ok.check("valid");
            let places = [0usize, 1, 31, 32, 63, 64, 65, 127, 128, 200, 383, 384, 399];
            for at in places {
                // An offset one past the start of the chunk, and slot 63 with all bits set,
                // whose 32-bit sum is 0.
                let past = build(at, &|s| s.push(0, New(s.out.len() as u32 + 1, 5)));
                let wraps = build(at, &|s| s.push(1, New(0, 9)));
                for (kind, s) in [("past the start", past), ("zero", wraps)] {
                    let e = s.decode().err().map(|e| e.to_string());
                    assert!(
                        e.as_ref().is_some_and(|e| e.contains("match out of bounds")),
                        "offset {kind} at {at}: {e:?}"
                    );
                }
            }
            // A repeat from before the start of the chunk.
            for t in 1..4 {
                let mut s = Streams::new(0, 13);
                s.push(3, Rep(t, 4));
                for _ in 0..200 {
                    s.push_random(3);
                }
                s.finish(100);
                assert!(s.decode().is_err(), "repeat {t} from before the start");
            }
            // Streams that end one symbol, or half, too early.
            for part in 0..7 {
                for half in [false, true] {
                    let mut s = build(usize::MAX, &|_| ());
                    let v = match part {
                        0 => &mut s.lits,
                        1 => &mut s.ell,
                        2 => &mut s.eml,
                        i => &mut s.offs[i - 3],
                    };
                    v.truncate(if half { v.len() / 2 } else { v.len() - 1 });
                    assert!(s.decode().is_err(), "short stream {part}, half {half}");
                }
            }
            // A block that claims another length than it has.
            let len = ok.out.len();
            for claim in [len - 101, len - 1, len + 1, len + 5000] {
                let chunk = ok.chunk_claiming(claim - ok.start);
                let r = decode_chunk(&chunk, claim, DecompressScratch::new());
                assert!(r.is_err(), "length {claim} instead of {len}");
            }
            // Missing extra bits read as zeros.
            for cut in [1, 2, 7, 8, 60, 300, 592, 593, ok.eb.len()] {
                let mut short = build(usize::MAX, &|_| ());
                let mut zeroed = build(usize::MAX, &|_| ());
                let keep = short.eb.len().saturating_sub(cut);
                short.eb.truncate(keep);
                zeroed.eb[keep..].fill(0);
                assert!(short.decode().ok() == zeroed.decode().ok(), "{cut} bytes cut");
            }
        }
    }

    #[test]
    fn p0_safety_malformed_and_slot63_guards() {
        // 1. Forged nchunks = u32::MAX must fail cleanly without OOM,
        //    and legacy UL v6/v8 headers must return Error::Unsupported.
        for ver in [6u8, 8u8] {
            let mut legacy = Vec::new();
            legacy.extend_from_slice(&[b'U', b'L', ver, 0]);
            put_u64(&mut legacy, 16);
            put_u32(&mut legacy, 0);
            put_u32(&mut legacy, 1);
            assert!(
                matches!(decompress(&legacy, 1), Err(Error::Unsupported(_))),
                "legacy UL v{ver} should be rejected"
            );
        }
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&[b'U', b'L', UL_VERSION, 0]);
        put_u64(&mut hdr, 1024);
        put_u32(&mut hdr, 0);
        put_u32(&mut hdr, u32::MAX);
        assert!(decompress(&hdr, 1).is_err());

        // 2. 64-bit orig_size >= 0xFFFF_FFF0 must not hit a 32-bit header cliff;
        //    instead it fails on actual size/stream mismatch.
        let mut hdr_big = Vec::new();
        hdr_big.extend_from_slice(&[b'U', b'L', UL_VERSION, 1]); // stored
        put_u64(&mut hdr_big, 0x1_0000_0000u64);
        put_u32(&mut hdr_big, 0);
        put_u32(&mut hdr_big, 0);
        let err_big = decompress(&hdr_big, 1).unwrap_err();
        assert!(matches!(
            err_big,
            Error::CorruptStream(ref m) if m == "corrupt stored UL"
        ));

        // 3. Forged bcj_nsegs = u32::MAX must fail cleanly without overflow or OOM.
        let mut bcj_chunk = Vec::new();
        bcj_chunk.push(1); // chunk_flags: BCJ enabled
        put_u32(&mut bcj_chunk, u32::MAX);
        let mut dst = vec![MaybeUninit::<u8>::uninit(); 64];
        let mut sc = DecompressScratch::new();
        assert!(decompress_chunk(&bcj_chunk, &mut dst, &mut sc).is_err());

        // 4. Forged ell_sz / eml_sz > n_seqs must fail cleanly without OOM.
        for &(ell_sz, eml_sz) in &[(u32::MAX, 0u32), (0u32, u32::MAX), (100u32, 0u32)] {
            let mut blk = Vec::new();
            blk.push(0); // flags: lit_mode=0, has_align4=false
            put_varint_u32(&mut blk, 1); // n_lits
            put_varint_u32(&mut blk, 1); // n_seqs
            for _ in 0..4 {
                put_varint_u32(&mut blk, 0);
            }
            put_varint_u32(&mut blk, 0); // last_ll
            put_varint_u32(&mut blk, ell_sz);
            put_varint_u32(&mut blk, eml_sz);
            put_varint_u32(&mut blk, 0); // eb_sz
            let mut chunk = Vec::new();
            chunk.push(0); // chunk_flags
            put_u32(&mut chunk, 64); // blk_len
            chunk.push(1); // mode=compressed
            put_u32(&mut chunk, blk.len() as u32);
            chunk.extend_from_slice(&blk);
            assert!(decompress_chunk(&chunk, &mut dst, &mut sc).is_err());
        }

        // 5. Slot 63 + ev = 0x3FFF_FFFF wraps oe.base + ev to 0 in u32 (0x1_0000_0000).
        //    Must be rejected in BOTH the 32-token batch fast loop and the tail loop.
        for &(blk_len, n_seqs, eb_len) in &[
            (2048usize, 32usize, 352usize), // hits 32-token batch fast loop
            (10usize, 1usize, 4usize),      // hits safe tail loop
        ] {
            let n_lits = blk_len - 2 * n_seqs;
            let last_ll = (n_lits - n_seqs) as u32;
            let mut rans_sc = Vec::new();
            let mut blk = Vec::new();
            blk.push(0); // lit_mode=0, has_align4=false
            put_varint_u32(&mut blk, n_lits as u32);
            put_varint_u32(&mut blk, n_seqs as u32);
            put_varint_u32(&mut blk, n_seqs as u32); // n_offs[0] = n_seqs
            put_varint_u32(&mut blk, 0);
            put_varint_u32(&mut blk, 0);
            put_varint_u32(&mut blk, 0);
            put_varint_u32(&mut blk, last_ll);
            put_varint_u32(&mut blk, 0); // ell_sz
            put_varint_u32(&mut blk, 0); // eml_sz
            put_varint_u32(&mut blk, eb_len as u32);

            let lits = vec![b'A'; n_lits];
            rans4_encode::<11>(&lits, 256, &mut blk, &mut rans_sc);
            let toks = vec![4u8 * 48 + 1; n_seqs]; // otype=4, mlc=0 (ml=2), llc=1 (ll=1)
            rans4_encode::<12>(&toks, 244, &mut blk, &mut rans_sc);
            let slots = vec![63u8; n_seqs];
            rans4_encode::<10>(&slots, 64, &mut blk, &mut rans_sc);
            for _ in 1..4 {
                rans4_encode::<10>(&[], 64, &mut blk, &mut rans_sc);
            }
            rans4_encode::<10>(&[], 48, &mut blk, &mut rans_sc);
            rans4_encode::<10>(&[], 48, &mut blk, &mut rans_sc);
            let mut eb = vec![0u8; eb_len];
            eb[0] = 0xFF;
            eb[1] = 0xFF;
            eb[2] = 0xFF;
            eb[3] = 0x3F;
            blk.extend_from_slice(&eb);

            let mut chunk = Vec::new();
            chunk.push(0);
            put_u32(&mut chunk, blk_len as u32);
            chunk.push(1);
            put_u32(&mut chunk, blk.len() as u32);
            chunk.extend_from_slice(&blk);

            let mut out_dst = vec![MaybeUninit::<u8>::uninit(); blk_len];
            let err = decompress_chunk(&chunk, &mut out_dst, &mut sc).unwrap_err();
            assert!(
                matches!(err, Error::CorruptStream(ref m) if m == "match out of bounds"),
                "slot 63 wrap must be rejected (blk_len={blk_len}, n_seqs={n_seqs}): {err}"
            );
        }

        // 6. compress_owned parity with compress (including repr-triggering XML input).
        let mut xml = Vec::new();
        xml.extend_from_slice(b"<?xml version=\"1.0\"?><root>");
        for i in 0..1000u32 {
            xml.extend_from_slice(
                format!("<item id=\"{i}\"><name>Item {i}</name><val>{}</val></item>", i * 7)
                    .as_bytes(),
            );
        }
        xml.extend_from_slice(b"</root>");
        let c_ref = compress(&xml, 5, 1);
        let c_own = compress_owned(xml.clone(), 5, 1);
        assert_eq!(c_ref, c_own);
        assert_eq!(decompress(&c_own, 1).unwrap(), xml);
    }

    #[test]
    fn a_worker_that_panics_ends_the_file_pipelines() {
        // Two workers keep four chunks in flight: with six, the reader waits for room.
        let data = words(6 * chunk_size_for_level(1), 11);
        let archive = compress(&data, 1, 4);
        assert_eq!(archive[3], 0, "neither stored nor transformed");
        crate::pipeline_tests::Pipelines {
            name: "cl",
            compress: compress_file_streaming,
            decompress: decompress_file_streaming,
        }
        .check(2, (&data, 6), (&archive, 6), |arc| {
            // The first chunk claims more x86 filter segments than it can have.
            arc[UL_HEADER + 8..UL_HEADER + 13].copy_from_slice(&[1, 255, 255, 255, 255]);
        });
    }

    #[test]
    fn streaming_file_io_parity_and_edge_cases() {
        let dir = std::env::temp_dir().join(format!(
            "ultrazip_cl_stream_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p_in = dir.join("in.bin");
        let p_arc = dir.join("out.ul");
        let p_dec = dir.join("dec.bin");
        let s_in = p_in.to_str().unwrap();
        let s_arc = p_arc.to_str().unwrap();
        let s_dec = p_dec.to_str().unwrap();

        // 1. Empty file
        std::fs::write(&p_in, b"").unwrap();
        let (orig, comp) = compress_file_streaming(s_in, s_arc, 3, 2).unwrap();
        assert_eq!((orig, comp), (0, UL_HEADER as u64));
        assert_eq!(std::fs::read(&p_arc).unwrap(), compress(&[], 3, 1));
        assert_eq!(
            decompress_file_streaming(s_arc, s_dec, 2).unwrap(),
            Some((UL_HEADER as u64, 0))
        );
        assert_eq!(std::fs::read(&p_dec).unwrap(), b"");

        // 2. Small incompressible file (stored fallback)
        let tiny = b"hello world incompressible!";
        std::fs::write(&p_in, tiny).unwrap();
        let (orig, comp) = compress_file_streaming(s_in, s_arc, 3, 1).unwrap();
        assert_eq!(orig, tiny.len() as u64);
        assert_eq!(comp, (tiny.len() + UL_HEADER) as u64);
        assert_eq!(std::fs::read(&p_arc).unwrap(), compress(tiny, 3, 1));
        assert_eq!(
            decompress_file_streaming(s_arc, s_dec, 1).unwrap(),
            Some((comp, orig))
        );
        assert_eq!(std::fs::read(&p_dec).unwrap(), tiny);

        // 3. Multi-chunk compressible payload (> 4 MB so cl 3 splits into 2 chunks)
        let mut payload = Vec::with_capacity(5 * 1024 * 1024);
        let pattern = b"UltraZip streaming UL v7 wire-compatibility verification payload 0123456789! ";
        for i in 0..68_000u32 {
            payload.extend_from_slice(pattern);
            payload.extend_from_slice(&i.to_le_bytes());
        }
        std::fs::write(&p_in, &payload).unwrap();
        let mem_arc3 = compress(&payload, 3, 1);
        for &thr in &[1usize, 2usize] {
            let (orig, comp) = compress_file_streaming(s_in, s_arc, 3, thr).unwrap();
            assert_eq!(orig, payload.len() as u64);
            let disk_arc = std::fs::read(&p_arc).unwrap();
            assert_eq!(comp, disk_arc.len() as u64);
            assert_eq!(disk_arc, mem_arc3, "cl3 streaming archive must be byte-identical (T={thr})");

            let dec_res = decompress_file_streaming(s_arc, s_dec, thr).unwrap();
            assert_eq!(dec_res, Some((comp, orig)));
            assert_eq!(std::fs::read(&p_dec).unwrap(), payload);
        }

        // 4. Corrupt CRC rejected and partial output cleaned up
        let mut bad_arc = mem_arc3.clone();
        bad_arc[12] ^= 0xFF;
        std::fs::write(&p_arc, &bad_arc).unwrap();
        assert!(decompress_file_streaming(s_arc, s_dec, 2).is_err());

        // 5. repr_id != 0 archive returns Ok(None) so caller falls back to in-memory decompress
        let mut xml = Vec::new();
        xml.extend_from_slice(b"<?xml version=\"1.0\"?><root>");
        for i in 0..1000u32 {
            xml.extend_from_slice(
                format!("<item id=\"{i}\"><name>Item {i}</name><val>{}</val></item>", i * 7)
                    .as_bytes(),
            );
        }
        xml.extend_from_slice(b"</root>");
        let repr_arc5 = compress(&xml, 5, 1);
        assert_eq!((repr_arc5[3] >> 1) & 0x0F, 0, "expected repr_id == 0 on XML cl 5");
        let repr_arc = compress(&xml, 6, 1);
        assert_ne!((repr_arc[3] >> 1) & 0x0F, 0, "expected repr_id != 0 on XML cl 6");
        let p_repr_dec = dir.join("repr_dec.bin");
        let _ = std::fs::remove_file(&p_repr_dec);
        std::fs::write(&p_arc, &repr_arc).unwrap();
        assert_eq!(
            decompress_file_streaming(s_arc, p_repr_dec.to_str().unwrap(), 1).unwrap(),
            None
        );
        assert!(!p_repr_dec.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn bench_streaming_enwik8() {
        use std::time::Instant;
        let in_path = r"C:\Users\dev\Desktop\IA workspace\ultra-zip\corpus\files\enwik8";
        let dir = std::env::temp_dir().join("ultrazip_stream_bench");
        std::fs::create_dir_all(&dir).unwrap();
        let arc_path = dir.join("enwik8.cl3.stream.ul");
        let dec_path = dir.join("enwik8.cl3.stream.dec");
        let s_arc = arc_path.to_str().unwrap();
        let s_dec = dec_path.to_str().unwrap();

        let t0 = Instant::now();
        let (orig, comp) = compress_file_streaming(in_path, s_arc, 3, 1).unwrap();
        let tc = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let dec_res = decompress_file_streaming(s_arc, s_dec, 1).unwrap().unwrap();
        let td = t1.elapsed().as_secs_f64();
        assert_eq!(dec_res, (comp, orig));

        // Verify exact byte parity of archive against in-memory compress AND decompressed output
        let orig_bytes = std::fs::read(in_path).unwrap();
        let dec_bytes = std::fs::read(&dec_path).unwrap();
        assert_eq!(dec_bytes, orig_bytes, "streaming decompressed output mismatch");
        let mem_arc = compress(&orig_bytes, 3, 1);
        let stream_arc = std::fs::read(&arc_path).unwrap();
        assert_eq!(stream_arc, mem_arc, "streaming archive not byte-identical to in-memory");

        println!(
            "STREAMING enwik8 cl3 1T: {} -> {} B | c={:.2} MB/s ({:.2}s) | d={:.2} MB/s ({:.2}s) | ARC_PARITY=OK RT=OK",
            orig,
            comp,
            (orig as f64 / 1_048_576.0) / tc,
            tc,
            (orig as f64 / 1_048_576.0) / td,
            td,
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn bench_streaming_enwik8_compress_rss() {
        use std::time::Instant;
        let in_path = r"C:\Users\dev\Desktop\IA workspace\ultra-zip\corpus\files\enwik8";
        let arc_path = std::env::temp_dir().join("ultrazip_enwik8_cl3_stream_rss.ul");
        let t0 = Instant::now();
        let (orig, comp) =
            compress_file_streaming(in_path, arc_path.to_str().unwrap(), 3, 1).unwrap();
        let tc = t0.elapsed().as_secs_f64();
        println!(
            "STREAM_C enwik8 cl3 1T: {} -> {} B | {:.2} MB/s ({:.2}s)",
            orig,
            comp,
            (orig as f64 / 1_048_576.0) / tc,
            tc
        );
    }

    #[test]
    #[ignore]
    fn bench_streaming_enwik8_decompress_rss() {
        use std::time::Instant;
        let arc_path = std::env::temp_dir().join("ultrazip_enwik8_cl3_stream_rss.ul");
        let dec_path = std::env::temp_dir().join("ultrazip_enwik8_cl3_stream_rss.dec");
        let t0 = Instant::now();
        let (in_b, out_b) = decompress_file_streaming(
            arc_path.to_str().unwrap(),
            dec_path.to_str().unwrap(),
            1,
        )
        .unwrap()
        .unwrap();
        let td = t0.elapsed().as_secs_f64();
        println!(
            "STREAM_D enwik8 cl3 1T: {} -> {} B | {:.2} MB/s ({:.2}s)",
            in_b,
            out_b,
            (out_b as f64 / 1_048_576.0) / td,
            td
        );
    }

    #[test]
    fn adaptive_lit_prec_roundtrip_and_corrupt() {
        // 1. Broad flat-tail distribution (~128 KiB, 90% over 16 symbols + 10% across all 256 values)
        // triggers heavy P=10/P=11 floor clamping; verify lossless roundtrip across L1/L4/L5/L6 and
        // that high_prec flag (0x80) is actually emitted.
        let n = 128 * 1024;
        let mut pcm = Vec::with_capacity(n);
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..n {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let pick = (seed >> 48) % 100;
            let b = if pick < 90 {
                128u8 + ((seed >> 24) & 15) as u8
            } else {
                ((seed >> 16) & 0xFF) as u8
            };
            pcm.push(b);
        }

        let count_hp_flags = |arc: &[u8]| -> (usize, usize) {
            assert_eq!(arc[3] & 1, 0, "expected compressed UL archive, got raw store");
            let nchunks = get_u32(&arc[16..20]) as usize;
            let mut p = UL_HEADER;
            let mut hp = 0usize;
            let mut hp_ctx_with_seqs = 0usize;
            for _ in 0..nchunks {
                let csize = get_u32(&arc[p + 4..p + 8]) as usize;
                let chunk = &arc[p + 8..p + 8 + csize];
                p += 8 + csize;
                let mut q = 1usize;
                if chunk[0] & 1 != 0 {
                    let nsegs = get_u32(&chunk[q..]) as usize;
                    q += 4 + nsegs.div_ceil(8);
                }
                while q < chunk.len() {
                    let blen = get_u32(&chunk[q..]) as usize;
                    let bmode = chunk[q + 4];
                    q += 5;
                    if bmode == 0 {
                        q += blen;
                        continue;
                    }
                    let bsize = get_u32(&chunk[q..]) as usize;
                    let flags = chunk[q + 4];
                    if (flags & 0x80) != 0 {
                        hp += 1;
                        let lit_mode = flags & 7;
                        let mut sp = q + 5;
                        let _n_lits = get_varint_u32(chunk, &mut sp);
                        let n_seqs = get_varint_u32(chunk, &mut sp).unwrap_or(0);
                        if n_seqs > 0 && (2..=6).contains(&lit_mode) {
                            hp_ctx_with_seqs += 1;
                        }
                    }
                    q += 4 + bsize;
                }
            }
            (hp, hp_ctx_with_seqs)
        };

        for level in [1, 4, 5, 6] {
            let arc = compress(&pcm, level, 1);
            let dec = decompress(&arc, 1).expect("decompress failed");
            assert_eq!(dec, pcm, "roundtrip mismatch at L{level}");
            // Levels 1 to 5 want more of a gain for it.
            assert_eq!(
                count_hp_flags(&arc).0 > 0,
                level >= 6,
                "blk_flags & 0x80 on broad-alphabet PCM at L{level}"
            );
        }

        // 1b. Mixed block (`n_seqs > 0`) with 256-byte matches scattered every 4096 bytes inside
        // 128 KiB of class-conditional skewed-peak + uniform-tail bytes so the splitter keeps
        // them together and `lit_mode >= 2` picks `high_prec` (`0x80`) at L6/L7.
        let mut mixed = Vec::with_capacity(128 * 1024);
        let mut mseed = 0x9E37_79B9_7F4A_7C15u64;
        let mut prev_b = 0u8;
        let mut pat256 = [0u8; 256];
        for i in 0..256 {
            pat256[i] = ((i as u8).wrapping_mul(37)).wrapping_add(0xA5);
        }
        while mixed.len() < 128 * 1024 {
            let pos = mixed.len();
            if pos % 4096 == 0 && pos + 256 <= 128 * 1024 {
                mixed.extend_from_slice(&pat256);
                prev_b = pat256[255];
                continue;
            }
            mseed ^= mseed << 13;
            mseed ^= mseed >> 7;
            mseed ^= mseed << 17;
            let b = if (mseed & 0xFF) < 236 {
                let next_cls = ((prev_b >> 6).wrapping_add(1)) & 3;
                (next_cls << 6) | (((mseed >> 8) & 63) as u8)
            } else {
                ((mseed >> 16) & 0xFF) as u8
            };
            mixed.push(b);
            prev_b = b;
        }
        for level in [6, 7] {
            let arc = compress(&mixed, level, 1);
            let dec = decompress(&arc, 1).expect("mixed n_seqs>0 decompress failed");
            assert_eq!(dec, mixed, "mixed n_seqs>0 roundtrip mismatch at L{level}");
            assert!(
                count_hp_flags(&arc).1 > 0,
                "expected n_seqs > 0 with high_prec context literal mode at L{level}"
            );
        }

        // 2. Multi-block chunk cycling P=12 (mode 0) -> P=12 (mode 4 cfg=0) -> P=10 (mode 4 cfg=3) ->
        // P=11 (mode 5) -> P=12 (mode 7) -> P=12 (mode 0) via direct block assembly.
        let mut total_bytes = Vec::new();
        let mut chunk = vec![0u8]; // chunk_flags = 0
        let specs: &[(usize, u8, bool)] = &[
            (0, 0, true),  // Order0 P=12
            (4, 0, true),  // PosSub 16 P=12 (decode_lit_only_ctx::<4, 12>)
            (4, 3, false), // PosSub 64 P=10
            (5, 0, true),  // Pos4Raw 32 P=11 (decode_lit_only_ctx_dyn)
            (6, 5, true),  // ClassShift shift=5 (8) P=12 (decode_lit_only_ctx::<6, 12>)
            (7, 4, true),  // Quartered shift=4 (16) P=12
            (0, 0, true),  // Order0 P=12 again (tests lit01_pb reuse)
        ];
        let mut hist = TableHistory::new();
        let mut scratch = Vec::new();
        let mut ctx_scratch = Rans2CtxScratch::new();
        for (idx, &(lm, cfg, hp)) in specs.iter().enumerate() {
            let blk_start = total_bytes.len();
            let blen = 2048usize;
            let mut x = 0x5555_AAAA_1111_0000u64 ^ ((idx as u64 + 1) * 0x9E37_79B9);
            for j in 0..blen {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                total_bytes.push(((x >> 16) as u8).wrapping_add((j & 7) as u8));
            }
            let blk = &total_bytes[blk_start..blk_start + blen];

            let mut lit_enc = Vec::new();
            let flags = (lm as u8)
                | if lm == 4 { (cfg & 3) << 5 } else { 0u8 }
                | if hp { 0x80u8 } else { 0u8 };
            let mut bpay = vec![flags];
            put_varint_u32(&mut bpay, blen as u32);
            put_varint_u32(&mut bpay, 0); // literal-only block
            match lm {
                0 => {
                    let mut next_row = hist.lit01;
                    let mut next_pb = hist.lit01_pb;
                    encode_lit01_adaptive(
                        blk, &byte_counts(blk), TableEffort::Full, hp, &mut lit_enc, &mut scratch,
                        hist.lit01_pb, &hist.lit01, &mut next_pb, &mut next_row,
                    );
                    hist.lit01_pb = next_pb;
                    hist.lit01 = next_row;
                }
                4 => {
                    let (nctx, pos_mask, pos_sh, prev_sh) = pos_sub_params(cfg);
                    let mut syms = Vec::with_capacity(blen);
                    let mut ctxs = Vec::with_capacity(blen);
                    for p in 0..blen {
                        let pos = blk_start + p;
                        let c = total_bytes[pos];
                        let prev = if pos > 0 { total_bytes[pos - 1] } else { 0 };
                        syms.push(c.wrapping_sub(prev));
                        ctxs.push((((pos & pos_mask) as u8) << pos_sh) | (prev >> prev_sh));
                    }
                    let mut next_pb = hist.lit_ctx_pb;
                    let mut next_rows = hist.lit_ctx;
                    encode_ctx_adaptive(
                        &syms, &ctxs, nctx, hp, &mut lit_enc, &mut scratch, &mut ctx_scratch,
                        &hist.lit_ctx_pb, &hist.lit_ctx, &mut next_pb, &mut next_rows,
                    );
                    hist.lit_ctx_pb = next_pb;
                    hist.lit_ctx = next_rows;
                }
                5 => {
                    let mut ctxs = Vec::with_capacity(blen);
                    for p in 0..blen {
                        let pos = blk_start + p;
                        let prev = if pos > 0 { total_bytes[pos - 1] } else { 0 };
                        ctxs.push((((pos & 3) as u8) << 3) | (prev >> 5));
                    }
                    let mut next_pb = hist.lit_ctx_pb;
                    let mut next_rows = hist.lit_ctx;
                    encode_ctx_adaptive(
                        blk, &ctxs, 32, hp, &mut lit_enc, &mut scratch, &mut ctx_scratch,
                        &hist.lit_ctx_pb, &hist.lit_ctx, &mut next_pb, &mut next_rows,
                    );
                    hist.lit_ctx_pb = next_pb;
                    hist.lit_ctx = next_rows;
                }
                6 => {
                    lit_enc.push(cfg);
                    let mut ctxs = Vec::with_capacity(blen);
                    for p in 0..blen {
                        let pos = blk_start + p;
                        let prev = if pos > 0 { total_bytes[pos - 1] } else { 0 };
                        ctxs.push(prev >> cfg);
                    }
                    let nctx = 256usize >> cfg;
                    let mut next_pb = hist.lit_ctx_pb;
                    let mut next_rows = hist.lit_ctx;
                    encode_ctx_adaptive(
                        blk, &ctxs, nctx, hp, &mut lit_enc, &mut scratch, &mut ctx_scratch,
                        &hist.lit_ctx_pb, &hist.lit_ctx, &mut next_pb, &mut next_rows,
                    );
                    hist.lit_ctx_pb = next_pb;
                    hist.lit_ctx = next_rows;
                }
                7 => {
                    lit_enc.push(cfg);
                    let mut tree = [[0u32; 256]; 16];
                    rans4q_class_counts(blk, u32::from(cfg), &mut tree);
                    let mut next_pb = hist.lit_ctx_pb;
                    let mut next_rows = hist.lit_ctx;
                    rans4q_class_encode::<12>(
                        blk, u32::from(cfg), &tree, TableEffort::Full, &mut lit_enc, &mut scratch,
                        &mut ctx_scratch,
                        Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
                        Some((&mut next_pb, &mut next_rows)),
                    );
                    hist.lit_ctx_pb = next_pb;
                    hist.lit_ctx = next_rows;
                }
                _ => unreachable!(),
            }
            bpay.extend_from_slice(&lit_enc);
            put_u32(&mut chunk, blen as u32);
            chunk.push(1);
            put_u32(&mut chunk, bpay.len() as u32);
            chunk.extend_from_slice(&bpay);
        }
        let mut dst = vec![MaybeUninit::<u8>::uninit(); total_bytes.len()];
        let mut sc = DecompressScratch::new();
        decompress_chunk(&chunk, &mut dst, &mut sc).expect("mixed high-prec chunk failed");
        let got: Vec<u8> = dst.iter().map(|d| unsafe { d.assume_init() }).collect();
        assert_eq!(got, total_bytes, "mixed high-prec chunk mismatch");
        assert_prefixes(&chunk, &total_bytes, "hand-built high-prec literal-only");

        // 3. Corrupt high_prec (0x80) with nctx > 32 rejected on modes 2, 4, 6, 7.
        let make_hp_chunk = |flags: u8, hdr: &[u8]| -> Vec<u8> {
            let mut bpay = vec![flags];
            put_varint_u32(&mut bpay, 16);
            put_varint_u32(&mut bpay, 0);
            bpay.extend_from_slice(hdr);
            let mut ch = vec![0u8];
            put_u32(&mut ch, 16);
            ch.push(1);
            put_u32(&mut ch, bpay.len() as u32);
            ch.extend_from_slice(&bpay);
            ch
        };
        let mut bad_dst = vec![MaybeUninit::<u8>::uninit(); 16];
        let mode2_33 = {
            let mut h = vec![32u8]; // k = 32 -> nctx = 33
            h.extend_from_slice(&[0u8; 32]);
            h
        };
        for bad_chunk in [
            make_hp_chunk(0x80 | 2, &mode2_33),      // mode 2 nctx = 33
            make_hp_chunk(0x80 | (3 << 5) | 4, &[]), // mode 4 sub_cfg=3 nctx = 64
            make_hp_chunk(0x80 | 6, &[2]),           // mode 6 shift=2 nctx = 64
            make_hp_chunk(0x80 | 7, &[2]),           // mode 7 shift=2 nctx = 64
        ] {
            let err = decompress_chunk(&bad_chunk, &mut bad_dst, &mut sc).unwrap_err();
            assert!(
                matches!(err, Error::CorruptStream(ref m) if m == "corrupt high-precision literal context count"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn mdl_block_splitter_finds_order0_and_order1_boundaries() {
        let mut hs = LitModeHistScratch::new();
        let next_rng = |state: &mut u64| -> u8 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*state >> 24) as u8
        };

        // 1. Stationary 512 KiB noise must not split at either block size.
        let mut s = 0x1234_5678_9abc_def0u64;
        let noise: Vec<u8> = (0..512 * 1024).map(|_| next_rng(&mut s)).collect();
        assert_eq!(choose_adaptive_blk_len(&noise, 0, noise.len(), 256 * 1024, &mut hs), 256 * 1024);
        assert_eq!(choose_adaptive_blk_len(&noise, 0, noise.len(), 512 * 1024, &mut hs), 512 * 1024);
        assert!(hs.cnt256.iter().all(|row| row.iter().all(|&c| c == 0)));

        // 2. Three-regime buffer: A (128K) + B (256K) + A (128K) splits cleanly at boundaries.
        let mut mixed = Vec::with_capacity(512 * 1024);
        for _ in 0..128 * 1024 {
            mixed.push(next_rng(&mut s) & 0x3F);
        }
        for _ in 0..256 * 1024 {
            mixed.push(128 + (next_rng(&mut s) & 0x3F));
        }
        for _ in 0..128 * 1024 {
            mixed.push(next_rng(&mut s) & 0x3F);
        }
        assert_eq!(choose_adaptive_blk_len(&mixed, 0, mixed.len(), 2048 * 1024, &mut hs), 128 * 1024);
        assert_eq!(
            choose_adaptive_blk_len(&mixed, 128 * 1024, mixed.len(), 2048 * 1024, &mut hs),
            256 * 1024
        );

        // 3. Pure Order-1 transition shift with identical 50/50 marginals (0x00 vs 0xFF).
        let mut ord1 = Vec::with_capacity(256 * 1024);
        for i in 0..128 * 1024 {
            ord1.push(if (i & 1) == 0 { 0x00 } else { 0xFF });
        }
        for i in 0..128 * 1024 {
            ord1.push(if ((i >> 6) & 1) == 0 { 0x00 } else { 0xFF });
        }
        assert_eq!(choose_adaptive_blk_len(&ord1, 0, ord1.len(), 256 * 1024, &mut hs), 128 * 1024);
        assert_eq!(choose_adaptive_blk_len(&ord1, 0, ord1.len(), 2048 * 1024, &mut hs), 128 * 1024);
        assert!(hs.cnt256.iter().all(|row| row.iter().all(|&c| c == 0)));

        // 4. Lossless roundtrip across L6 and L9 adaptive block splits.
        for level in [6, 9] {
            let compressed = compress(&mixed, level, 1);
            let roundtrip = decompress(&compressed, 1).expect("decompress mixed failed");
            assert_eq!(roundtrip, mixed, "level {level} roundtrip mismatch");
        }
    }

    /// Per-block decode profile of one file through the real Turbo transform + cl codec.
    /// `UZ_PROF_FILE=<path> [UZ_PROF_LEVEL=9] [UZ_PROF_SEG_MB=64] [UZ_PROF_REPS=5]`, run with
    /// `cargo test --release ... --lib cl::tests::prof_decode_file -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn prof_decode_file() {
        use crate::traits::Block;
        let Ok(path) = std::env::var("UZ_PROF_FILE") else {
            return;
        };
        let env_or = |k: &str, d: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        let level = env_or("UZ_PROF_LEVEL", 9) as i32;
        let seg = env_or("UZ_PROF_SEG_MB", 64) << 20;
        let reps = env_or("UZ_PROF_REPS", 5).max(1);
        let raw = std::fs::read(&path).expect("read UZ_PROF_FILE");
        let mut chunks = Vec::new();
        for part in raw.chunks(seg) {
            let kind = uz_transforms::scanner::scan_segment(part).kind;
            let (x, desc) = uz_transforms::dag::apply_owned_mt_level(
                part.to_vec(),
                uz_kernels::Tier::Turbo,
                kind,
                8,
                level,
            );
            let plan = uz_kernels::MemoryPlan::compute(
                encode_worker_bytes(level, seg.min(raw.len())),
                x.len(),
                desc.kind,
                uz_kernels::Tier::Turbo,
            );
            let mut out = Vec::new();
            ClCodec::encode_into(&x, level, &plan, &mut out);
            chunks.push((x, out));
        }
        let mut best = f64::INFINITY;
        let mut recs = Vec::new();
        for _ in 0..reps {
            dec_prof::RECS.with(|v| *v.borrow_mut() = Some(Vec::new()));
            let t = std::time::Instant::now();
            for (x, c) in &chunks {
                let d = decode_chunk(c, x.len(), DecompressScratch::new()).expect("decode");
                assert!(d == *x, "roundtrip mismatch");
            }
            let s = t.elapsed().as_secs_f64();
            let r = dec_prof::RECS.with(|v| v.borrow_mut().take().unwrap_or_default());
            if s < best {
                best = s;
                recs = r;
            }
        }
        let xlen: usize = chunks.iter().map(|(x, _)| x.len()).sum();
        let clen: usize = chunks.iter().map(|(_, c)| c.len()).sum();
        println!(
            "file {path} raw {} xform {xlen} cl {clen} best decode {:.1} ms = {:.1} MB/s raw",
            raw.len(),
            best * 1e3,
            raw.len() as f64 / 1e6 / best
        );
        let mut agg: BTreeMap<(u8, u8, u8, bool, bool), (usize, usize, usize, usize, u64, u64)> =
            BTreeMap::new();
        for r in &recs {
            let e = agg.entry(r.key).or_default();
            e.0 += 1;
            e.1 += r.blk_len;
            e.2 += r.n_lits;
            e.3 += r.n_seqs;
            e.4 += r.streams_ns;
            e.5 += r.loop_ns;
        }
        println!("(loop_mode,pb,tok,a4,litonly) blocks bytes lits seqs streams_ms loop_ms MB/s");
        for (k, e) in agg {
            println!(
                "{k:?} {} {} {} {} {:.2} {:.2} {:.1}",
                e.0,
                e.1,
                e.2,
                e.3,
                e.4 as f64 / 1e6,
                e.5 as f64 / 1e6,
                e.1 as f64 / 1e3 / ((e.4 + e.5) as f64 / 1e6)
            );
        }
    }

    /// The exact speed-ups of the optimal parser (`ParseTune`) change no coded byte: with
    /// one state per position (wide relaxation) and with several (secondary repeat skip).
    #[test]
    fn exact_dp_speedups_keep_the_coded_bytes() {
        // Records with long repeats at a few distances and scattered changes, so that
        // repeat matches of every length class are offered, next to the DP edge cases.
        let mut next_b = xorshift_bytes(0x5eed);
        let line: Vec<u8> = (0..97).map(|_| b'a' + next_b() % 20).collect();
        let mut records = Vec::new();
        for r in 0..600usize {
            let mut l = line.clone();
            for _ in 0..(r % 4) {
                let at = usize::from(next_b()) % l.len();
                l[at] = b'0' + next_b() % 10;
            }
            records.extend_from_slice(&l[..l.len() - r % 3]);
        }
        let mut inputs = dp_edge_inputs();
        inputs.push(records);
        inputs.push(words(60_000, 7));
        inputs.push(x86_like(60_000, 11));
        let all: Vec<u8> = inputs.concat();
        inputs.push(all);
        let code = |src: &[u8], level: i32, states: Option<DpStates>, tune: ParseTune| {
            PARSE_TUNE.set(tune);
            let mut st = WorkerEncState::for_level(level);
            let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
            opt.states = states;
            let mut out = Vec::new();
            compress_chunk_dispatch(src, level, level == 9, &mut out, &mut st, &mut Vec::new());
            PARSE_TUNE.set(ParseTune::DEFAULT);
            out
        };
        let plain = ParseTune { vec_relax: false, skip_sec_reps: false };
        // Both speed-ups must have been at work, or the comparison proves nothing.
        let (mut wide, mut skipped) = (0, 0);
        for (n, src) in inputs.iter().enumerate() {
            for level in [6, 7, 9] {
                for states in [
                    None,
                    Some(DpStates { slots: 2, last_only: false }),
                    Some(DpStates { slots: 4, last_only: true }),
                ] {
                    let want = code(src, level, states, plain);
                    for tune in [
                        ParseTune { vec_relax: true, ..plain },
                        ParseTune { skip_sec_reps: true, ..plain },
                        ParseTune::DEFAULT,
                    ] {
                        enc_prof::start();
                        let got = code(src, level, states, tune);
                        let fired = enc_prof::take().dp;
                        wide += fired.wide;
                        skipped += fired.sec_skips;
                        assert!(got == want, "input {n}, level {level}, {states:?}, {tune:?}");
                    }
                }
            }
        }
        // The wide relaxation exists only in AVX2 builds.
        let wide_built = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
        assert!(
            (wide > 0) == wide_built && skipped > 0,
            "wide {wide} (built: {wide_built}), skipped {skipped}"
        );
    }

    /// Stage profile of the encoder on one file through the real Turbo transform + cl codec.
    /// `UZ_PROF_FILE=<path>[;<path>...] [UZ_PROF_LEVEL=9] [UZ_PROF_SEG_MB=4] [UZ_PROF_REPS=1]
    /// [UZ_PROF_FAST=3] [UZ_PROF_OPT=0:0:0] [UZ_PROF_WAIT_S=0] [UZ_PROF_OUT=<file to append
    /// to>] [UZ_PROF_MEM_MB=0]` (0: the level's own worker budget; a roomy one turns the dense
    /// tree of levels 6, 7 and 9 on); levels,
    /// `UZ_PROF_FAST` (the exact speed-ups switched on: 1 wide relaxation, 2 secondary
    /// repeat skip) and `UZ_PROF_OPT` (`passes:depth:nice` in place of the level's search
    /// effort, 0 keeps it) take comma lists. Equal `hash` values mean the same coded
    /// bytes. Run with
    /// `cargo test --release ... --lib cl::tests::prof_encode_file -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn prof_encode_file() {
        use crate::traits::Block;
        let Ok(path) = std::env::var("UZ_PROF_FILE") else {
            return;
        };
        let env_or = |k: &str, d: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        let seg = env_or("UZ_PROF_SEG_MB", 4) << 20;
        let reps = env_or("UZ_PROF_REPS", 1).max(1);
        let levels: Vec<i32> = std::env::var("UZ_PROF_LEVEL")
            .unwrap_or_else(|_| "9".into())
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let fasts: Vec<u8> = std::env::var("UZ_PROF_FAST")
            .unwrap_or_else(|_| "3".into())
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let opts: Vec<(usize, u32, u32)> = std::env::var("UZ_PROF_OPT")
            .unwrap_or_else(|_| "0:0:0".into())
            .split(',')
            .filter_map(|v| {
                let mut it = v.trim().split(':').map(|x| x.parse::<u32>().ok());
                Some((it.next()?? as usize, it.next()??, it.next()??))
            })
            .collect();
        // Several files, `;` between them, are profiled one after the other.
        let files: Vec<(&str, Vec<u8>)> =
            path.split(';').map(|p| (p, std::fs::read(p).expect("read UZ_PROF_FILE"))).collect();
        // Time to pin the process to a core before anything is measured.
        std::thread::sleep(std::time::Duration::from_secs(env_or("UZ_PROF_WAIT_S", 0) as u64));
        let runs = files.iter().flat_map(|file| {
            let (levels, fasts, opts) = (&levels, &fasts, &opts);
            levels.iter().flat_map(move |&l| {
                fasts.iter().flat_map(move |&f| opts.iter().map(move |&o| (file, l, f, o)))
            })
        });
        for ((path, raw), level, fast, opt) in runs {
            PARSE_TUNE.set(ParseTune { vec_relax: fast & 1 != 0, skip_sec_reps: fast & 2 != 0 });
            OPT_TWEAK.set(opt);
            let mut best: Option<(f64, f64, f64, usize, usize, enc_prof::Sums)> = None;
            // FNV-1a of every coded segment: equal hashes mean the same bytes.
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for _ in 0..reps {
                let (mut t_scan, mut t_xform, mut t_enc) = (0.0f64, 0.0f64, 0.0f64);
                let (mut xlen, mut clen) = (0usize, 0usize);
                enc_prof::start();
                for part in raw.chunks(seg) {
                    let t = std::time::Instant::now();
                    let kind = uz_transforms::scanner::scan_segment(part).kind;
                    t_scan += t.elapsed().as_secs_f64();
                    let t = std::time::Instant::now();
                    let (x, desc) = uz_transforms::dag::apply_owned_mt_level(
                        part.to_vec(),
                        uz_kernels::Tier::Turbo,
                        kind,
                        1,
                        level,
                    );
                    t_xform += t.elapsed().as_secs_f64();
                    let own = encode_worker_bytes(level, seg.min(raw.len()));
                    let plan = uz_kernels::MemoryPlan::compute(
                        own.max(env_or("UZ_PROF_MEM_MB", 0) << 20),
                        x.len(),
                        desc.kind,
                        uz_kernels::Tier::Turbo,
                    );
                    let mut out = Vec::new();
                    enc_prof::lap(enc_prof::OTHER);
                    let t = std::time::Instant::now();
                    ClCodec::encode_into(&x, level, &plan, &mut out);
                    t_enc += t.elapsed().as_secs_f64();
                    enc_prof::lap(enc_prof::OTHER);
                    for &b in &out {
                        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    xlen += x.len();
                    clen += out.len();
                }
                let sums = enc_prof::take();
                if best.as_ref().is_none_or(|b| t_enc + t_xform < b.1 + b.2) {
                    best = Some((t_scan, t_xform, t_enc, xlen, clen, sums));
                }
            }
            let (t_scan, t_xform, t_enc, xlen, clen, s) = best.unwrap();
            let total = t_scan + t_xform + t_enc;
            let tag = format!("fast={fast} opt={}:{}:{} hash={hash:016x}", opt.0, opt.1, opt.2);
            println!(
                "PROF file={path} level={level} {tag} seg={seg} raw={} xform={xlen} cl={clen} \
                 scan_s={t_scan:.3} xform_s={t_xform:.3} enc_s={t_enc:.3} total_s={total:.3} \
                 MBps={:.2}",
                raw.len(),
                raw.len() as f64 / 1e6 / total
            );
            let mut line = format!(
                "PROF_STAGES level={level} blocks={} positions={} searched={} match_words={} seqs={} dp={:?}",
                s.blocks, s.positions, s.searched, s.match_words, s.seqs, s.dp
            );
            for (name, ns) in enc_prof::NAMES.iter().zip(s.ns) {
                line.push_str(&format!(" {name}_s={:.3}", ns as f64 / 1e9));
            }
            println!("{line}");
            if let Ok(out) = std::env::var("UZ_PROF_OUT") {
                use std::io::Write as _;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
                writeln!(
                    f,
                    "PROF file={path} level={level} {tag} seg={seg} raw={} xform={xlen} cl={clen} \
                     scan_s={t_scan:.3} xform_s={t_xform:.3} enc_s={t_enc:.3} total_s={total:.3}",
                    raw.len()
                )
                .unwrap();
                writeln!(f, "{line}").unwrap();
            }
        }
        PARSE_TUNE.set(ParseTune::DEFAULT);
        OPT_TWEAK.set((0, 0, 0));
    }

    /// x86-like code: E8/E9 calls with near targets, so levels 5..=9 turn the filter on.
    fn x86_like(len: usize, seed: u64) -> Vec<u8> {
        let mut buf = words(len, seed);
        for i in (0..len.saturating_sub(5)).step_by(13) {
            buf[i] = if (i & 1) == 0 { 0xE8 } else { 0xE9 };
            let rel = (i * i % 512) as i32 * 64 - (i % BCJ_SEG_SIZE) as i32;
            buf[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
        }
        buf
    }

    /// Records whose leading byte predicts the token that follows (`tok_prev`).
    pub(super) fn token_records(len: usize, seed: u64) -> Vec<u8> {
        let words: [&[u8]; 8] = [
            b"dictionary", b"encyclopedia", b"compression", b"entropy",
            b"transform", b"context", b"modeling", b"archive",
        ];
        let mut state = seed | 1;
        let mut next_u = || -> usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut src = Vec::with_capacity(len + 64);
        while src.len() < len {
            let w0 = words[next_u() & 7];
            let w1 = words[next_u() & 7];
            src.push(b'\n');
            src.extend_from_slice(w0);
            src.push(b':');
            src.push(b'0' + (next_u() % 10) as u8);
            src.extend_from_slice(w1);
            src.push(b',');
            src.push(b'a' + (next_u() % 26) as u8);
            src.extend_from_slice(&w0[..4]);
            src.push(b' ');
        }
        src.truncate(len);
        src
    }

    /// Little-endian u32 records with a small stride: aligned offsets (`align4`).
    pub(super) fn u32_records(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(len + 4);
        let mut v = 0u32;
        while out.len() < len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v = v.wrapping_add((s & 0xFF) as u32);
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&(((s >> 8) & 0xF) as u32 * 0x1000).to_le_bytes());
        }
        out.truncate(len);
        out
    }

    fn code_chunk(src: &[u8], level: i32, opt_blk: usize, bcj: bool) -> Vec<u8> {
        let opts = ChunkOpts { level, allow_replay: false, bcj, opt_blk };
        let mut out = Vec::new();
        compress_chunk(src, opts, &mut out, &mut WorkerEncState::for_level(level), &mut Vec::new());
        out
    }

    /// Class-conditional skewed bytes with 256-byte copies every 4 KiB: context literals at
    /// high precision inside blocks with matches (as in the high-precision test).
    fn skewed_with_copies(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut prev_b = 0u8;
        let pat: [u8; 256] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(0xA5));
        while out.len() < len {
            let pos = out.len();
            if pos % 4096 == 0 && pos + 256 <= len {
                out.extend_from_slice(&pat);
                prev_b = pat[255];
                continue;
            }
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let b = if (s & 0xFF) < 236 {
                let next_cls = ((prev_b >> 6).wrapping_add(1)) & 3;
                (next_cls << 6) | (((s >> 8) & 63) as u8)
            } else {
                ((s >> 16) & 0xFF) as u8
            };
            out.push(b);
            prev_b = b;
        }
        out
    }

    /// Checks `decompress_chunk_prefix` against `src` at cuts on and around every block edge,
    /// 16 KiB into every block, and at pseudo-random places.
    pub(super) fn assert_prefixes(chunk: &[u8], src: &[u8], what: &str) {
        let mut cuts = vec![0usize, 1, src.len().saturating_sub(1), src.len()];
        let mut start = 0usize;
        for len in block_lens(chunk) {
            let e = start + len;
            cuts.extend([start + 1, start + (16 << 10), e - 1, e, e + 1]);
            start = e;
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ src.len() as u64;
        for _ in 0..24 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            cuts.push((rng % (src.len() as u64 + 1)) as usize);
        }
        for cut in cuts.into_iter().filter(|&c| c <= src.len()) {
            let got = ClCodec::decompress_chunk_prefix(chunk, cut)
                .unwrap_or_else(|e| panic!("{what}: prefix {cut}: {e}"));
            assert!(got == src[..cut], "{what}: prefix {cut} differs");
        }
        assert!(matches!(
            ClCodec::decompress_chunk_prefix(chunk, src.len() + 1),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn chunk_prefix_equals_the_start_of_a_full_decode() {
        use crate::traits::Block;
        let mut mixed = words(96 << 10, 3);
        mixed.extend_from_slice(&noise(80 << 10, 9, 0));
        mixed.extend_from_slice(&token_records(160 << 10, 5));
        mixed.extend_from_slice(&u32_records(96 << 10, 7));
        mixed.extend_from_slice(&noise(40 << 10, 11, 12));
        mixed.extend_from_slice(&long_runs(64 << 10, 13));
        mixed.extend_from_slice(&record_copies(96 << 10, 37, 17));
        let inputs: Vec<(&str, Vec<u8>, bool)> = vec![
            ("mixed", mixed, false),
            ("tokens", token_records(400 << 10, 21), false),
            ("skewed", skewed_with_copies(256 << 10), false),
            ("x86", x86_like(600 << 10, 23), true),
            ("tiny", b"abcabcabcabd".to_vec(), false),
        ];
        // Blocks seen: (raw, lz, align4, high_prec with matches, tok_prev). Literal-only blocks
        // at high precision and Order-2 literals are checked in the tests that build them.
        let mut seen = [0usize; 5];
        let mut bcj_chunks = 0usize;
        for (name, src, bcj) in &inputs {
            for level in [1, 4, 6, 9] {
                let chunk = code_chunk(src, level, OPT_MIN_BLOCK, *bcj);
                bcj_chunks += usize::from(chunk[0] & 1);
                let full = ClCodec::decode(&chunk, src.len(), level).unwrap();
                assert!(full == *src, "{name} L{level}: full roundtrip");
                for b in &crate::cl::audit::inspect_chunk(&chunk, src).unwrap().blocks {
                    seen[0] += usize::from(b.is_raw);
                    if !b.is_raw && b.n_seqs > 0 {
                        seen[1] += 1;
                        seen[2] += usize::from(b.has_align4);
                        seen[3] += usize::from(b.high_prec);
                        seen[4] += usize::from(b.has_tok_prev);
                    }
                }
                assert_prefixes(&chunk, src, &format!("{name} L{level}"));
            }
        }
        println!("prefix block kinds (raw, lz, align4, hp-lz, tok_prev): {seen:?}");
        for (i, kind) in ["raw", "lz", "align4", "high_prec lz", "tok_prev"].iter().enumerate() {
            assert!(seen[i] > 0, "no {kind} block was tested");
        }
        assert!(bcj_chunks > 0, "no chunk used the x86 filter");
    }

    #[test]
    fn chunk_prefix_rejects_malformed_and_truncated_headers() {
        let src = token_records(200 << 10, 31);
        let chunk = code_chunk(&src, 6, OPT_MIN_BLOCK, false);
        assert!(block_lens(&chunk).len() >= 3);
        // Truncated anywhere: the header walk sees it even for a one-byte prefix. (Cut after
        // its flags byte, the chunk reads as a valid empty chunk, too short for the prefix.)
        for cut in [0usize, 1, 3, 6, 9, chunk.len() / 3, chunk.len() / 2, chunk.len() - 1] {
            let r = ClCodec::decompress_chunk_prefix(&chunk[..cut], 1);
            let expected = if cut == 1 {
                matches!(r, Err(Error::InvalidInput(_)))
            } else {
                matches!(r, Err(Error::CorruptStream(_)))
            };
            assert!(expected, "truncation at {cut}: {r:?}");
        }
        // Trailing garbage, a zero-length block and an unknown block mode.
        let mut trailing = chunk.clone();
        trailing.extend_from_slice(&[1, 0, 0]);
        assert!(ClCodec::decompress_chunk_prefix(&trailing, 1).is_err());
        let mut zero = chunk.clone();
        zero[1..5].copy_from_slice(&0u32.to_le_bytes());
        assert!(ClCodec::decompress_chunk_prefix(&zero, 1).is_err());
        let mut mode = chunk.clone();
        mode[5] = 7;
        assert!(ClCodec::decompress_chunk_prefix(&mode, 1).is_err());
        // A damaged first block is caught when the prefix reaches into it.
        let mut bad = chunk.clone();
        let first_body = 1 + 5 + 4;
        for b in &mut bad[first_body + 1..first_body + 9] {
            *b ^= 0x5A;
        }
        let first_len = block_lens(&chunk)[0];
        let r = ClCodec::decompress_chunk_prefix(&bad, first_len);
        assert!(r.is_err() || r.unwrap() != src[..first_len], "damaged block decoded as valid");
        // An empty chunk decodes to an empty prefix, and only that.
        let empty = code_chunk(&[], 6, OPT_MIN_BLOCK, false);
        assert_eq!(ClCodec::decompress_chunk_prefix(&empty, 0).unwrap(), Vec::<u8>::new());
        assert!(ClCodec::decompress_chunk_prefix(&empty, 1).is_err());
    }

    /// Speed of a 16 KiB prefix against a full decode of a 4 MiB chunk.
    /// `UZ_PROF_FILE=<path> [UZ_PROF_LEVEL=6] [UZ_PROF_PREFIX_KB=16] [UZ_PROF_REPS=7]`.
    #[test]
    #[ignore]
    fn prof_prefix_decode() {
        use crate::traits::Block;
        let Ok(path) = std::env::var("UZ_PROF_FILE") else {
            return;
        };
        let env_or = |k: &str, d: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        let level = env_or("UZ_PROF_LEVEL", 6) as i32;
        let prefix = env_or("UZ_PROF_PREFIX_KB", 16) << 10;
        let reps = env_or("UZ_PROF_REPS", 7).max(1);
        let raw = std::fs::read(&path).expect("read UZ_PROF_FILE");
        let src = &raw[..raw.len().min(4 << 20)];
        let kind = uz_transforms::scanner::scan_segment(src).kind;
        let plan = uz_kernels::MemoryPlan::compute(
            encode_worker_bytes(level, src.len()),
            src.len(),
            kind,
            uz_kernels::Tier::Turbo,
        );
        let mut chunk = Vec::new();
        ClCodec::encode_into(src, level, &plan, &mut chunk);
        let time = |f: &dyn Fn() -> Vec<u8>| -> f64 {
            (0..reps)
                .map(|_| {
                    let t = std::time::Instant::now();
                    std::hint::black_box(f());
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::INFINITY, f64::min)
        };
        let full = time(&|| ClCodec::decode(&chunk, src.len(), level).unwrap());
        let pre = time(&|| ClCodec::decompress_chunk_prefix(&chunk, prefix).unwrap());
        assert!(ClCodec::decompress_chunk_prefix(&chunk, prefix).unwrap() == src[..prefix]);
        println!(
            "prefix {} KiB of {} B chunk ({} B coded, L{level}, {} blocks): full {:.3} ms, prefix {:.3} ms, speedup {:.1}x",
            prefix >> 10,
            src.len(),
            chunk.len(),
            block_lens(&chunk).len(),
            full * 1e3,
            pre * 1e3,
            full / pre
        );
    }
}
