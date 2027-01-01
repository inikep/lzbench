//! Lossless repacking of MPEG-1 / MPEG-2 / MPEG-2.5 Layer III ("MP3") streams.
//!
//! Clean-room implementation written from the
//! public bitstream description in ISO/IEC 11172-3 (MPEG-1 audio) and ISO/IEC 13818-3 (MPEG-2
//! LSF audio): frame header, side information, scalefactor partitions, the Huffman code tables
//! of Annex B (table B.7) and the bit reservoir (`main_data_begin`). No external code was ported.
//! Magnitude stream separation and frequency/time/cross-channel modeling concepts are inspired
//! by Matthias Stirner's `packMP3` (clean-room) and H.264/HEVC CABAC binarization.
//!
//! # What the transform does
//!
//! An MP3 file is cut into items: literal byte runs (ID3v2 / ID3v1 / APE tags, junk, free-format
//! or truncated frames) and runs of consecutive Layer III frames. Inside a run the main-data
//! areas of all frames are concatenated into one reservoir stream `R`. Every frame whose main
//! data can be located inside `R` (`main_data_begin` points into the run, no overlap with the
//! previous parsed frame) is unpacked into scalefactors and quantized MDCT lines, re-encoded at
//! once and compared bit for bit with the source; any frame that fails keeps its main data as
//! raw bits. Everything that no parsed frame claims (stuffing, ancillary data, Xing/LAME tag
//! payloads, main data of raw frames) is kept verbatim in the gap stream.
//!
//! The output separates what a generic compressor models differently:
//!
//! | stream | content |
//! |---|---|
//! | `HDR` | 4 header bytes (+ 2 CRC bytes) per frame |
//! | `SI`  | side information per frame: parsed frames without `part2_3_length` and with the reservoir gap instead of `main_data_begin`; raw frames verbatim |
//! | `SCF` | transmitted scalefactors, one byte each |
//! | `C1`  | number of count1 quadruples per granule/channel |
//! | `MAG` | magnitudes of the quantized lines (`big_values` and count1 regions), one byte each, 255 = escape + LEB128 |
//! | `SGN` | sign bits of the non-zero lines, packed |
//! | `GAP` | reservoir bits claimed by no parsed frame, one byte-aligned chunk per gap |
//! | `LIT` | literal bytes |
//!
//! `MAG` is written in one of three deterministic layouts per block of `2^block_log2` frames:
//! frame-major (granule, channel, line), band-major (scalefactor band, granule/channel, line) or
//! line-major (line, granule/channel).
//!
//! The decoder recomputes `part2_3_length` and `main_data_begin` from the re-encoded data, so a
//! parsed frame costs no bits for them. All reads are bounds-checked; malformed input returns
//! `false`, never panics, and allocations are bounded by the input length.

// Index loops mirror the bitstream syntax of the standard.
#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

/// Format byte of the repacked stream.
pub const FORMAT: u8 = 1;

/// Order of the magnitude stream inside a block of frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// granule, channel, then line (the bitstream order).
    FrameMajor = 0,
    /// scalefactor band (long-block table), then granule/channel, then line inside the band.
    BandMajor = 1,
    /// line, then granule/channel.
    LineMajor = 2,
    /// frame-major, entropy-coded in the transform by an adaptive binary range coder with
    /// frequency/time neighbour contexts (`MAG` is then incompressible).
    Coded = 3,
}

impl Layout {
    fn from_u8(v: u8) -> Option<Layout> {
        match v {
            0 => Some(Layout::FrameMajor),
            1 => Some(Layout::BandMajor),
            2 => Some(Layout::LineMajor),
            3 => Some(Layout::Coded),
            _ => None,
        }
    }
}

/// Layout used by [`encode`] (chosen from the `mp3_repack_lab` ablation).
pub const DEFAULT_LAYOUT: Layout = Layout::Coded;
/// Block size (log2 of frames per layout block) used by [`encode`].
pub const DEFAULT_BLOCK_LOG2: u8 = 0;
/// Largest accepted `block_log2` (6 with [`Layout::Coded`]).
pub const MAX_BLOCK_LOG2: u8 = 12;
const MAX_BLOCK_LOG2_CODED: u8 = 6;
/// [`encode`] declines inputs with fewer parsed frames than this.
pub const MIN_PARSED_FRAMES: usize = 4;

const S_HDR: usize = 0;
const S_SI: usize = 1;
const S_SCF: usize = 2;
const S_C1: usize = 3;
const S_MAG: usize = 4;
const S_SGN: usize = 5;
const S_GAP: usize = 6;
const S_LIT: usize = 7;
/// Number of streams in the repacked format.
pub const NS: usize = 8;
/// Stream names, in format order.
pub const STREAM_NAMES: [&str; NS] = ["hdr", "si", "scf", "c1", "mag", "sgn", "gap", "lit"];

const MAX_MAG: u32 = 15 + 8191;

// ---------------------------------------------------------------------------------------------
// Bit I/O (MSB first, as in the MPEG audio bitstream)
// ---------------------------------------------------------------------------------------------

pub(crate) struct BitReader<'a> {
    d: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(d: &'a [u8], pos: usize, end: usize) -> Self {
        let end = end.min(d.len() * 8);
        BitReader { d, pos: pos.min(end), end }
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn left(&self) -> usize {
        self.end - self.pos
    }

    /// The next 32 bits (zero beyond the data; `end` is checked by `skip`).
    fn peek32(&self) -> u32 {
        let byte = self.pos >> 3;
        let mut v: u64 = 0;
        for k in 0..5 {
            v = (v << 8) | u64::from(*self.d.get(byte + k).unwrap_or(&0));
        }
        ((v << (self.pos & 7)) >> 8) as u32
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        if n > self.left() {
            return None;
        }
        self.pos += n;
        Some(())
    }

    /// Reads `n <= 32` bits.
    pub(crate) fn bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let v = if n == 32 { self.peek32() } else { self.peek32() >> (32 - n) };
        self.skip(n as usize)?;
        Some(v)
    }
}

pub(crate) struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        BitWriter { buf: Vec::new(), acc: 0, n: 0 }
    }

    /// Writes the low `bits <= 32` bits of `v`.
    pub(crate) fn put(&mut self, v: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mask = if bits >= 32 { u64::from(u32::MAX) } else { (1u64 << bits) - 1 };
        self.acc = (self.acc << bits) | (u64::from(v) & mask);
        self.n += bits;
        while self.n >= 8 {
            self.n -= 8;
            self.buf.push((self.acc >> self.n) as u8);
        }
    }

    pub(crate) fn bit_len(&self) -> usize {
        self.buf.len() * 8 + self.n as usize
    }

    /// Copies `nbits` bits of `src` starting at bit `start`.
    fn copy_bits(&mut self, src: &[u8], start: usize, nbits: usize) -> Option<()> {
        if start.checked_add(nbits)? > src.len() * 8 {
            return None;
        }
        let mut r = BitReader::new(src, start, start + nbits);
        let mut left = nbits;
        while left > 0 {
            let k = left.min(24) as u32;
            let v = r.bits(k)?;
            self.put(v, k);
            left -= k as usize;
        }
        Some(())
    }

    /// Pads to a byte boundary with zero bits and returns the bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put(0, pad);
        }
        self.buf
    }
}

/// True when bits `[start, start + nbits)` of `a` equal the first `nbits` bits of `b`.
fn bits_equal(a: &[u8], start: usize, b: &[u8], nbits: usize) -> bool {
    if start + nbits > a.len() * 8 || nbits > b.len() * 8 {
        return false;
    }
    let mut ra = BitReader::new(a, start, start + nbits);
    let mut rb = BitReader::new(b, 0, nbits);
    let mut left = nbits;
    while left > 0 {
        let k = left.min(32) as u32;
        if ra.bits(k) != rb.bits(k) {
            return false;
        }
        left -= k as usize;
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Varints and stream cursors
// ---------------------------------------------------------------------------------------------

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

struct Cur<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Cur<'a> {
    fn new(d: &'a [u8]) -> Self {
        Cur { d, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.d.len() - self.pos
    }

    fn u8(&mut self) -> Option<u8> {
        let v = *self.d.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.remaining() {
            return None;
        }
        let s = &self.d[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }

    fn varint(&mut self) -> Option<u64> {
        let mut v: u64 = 0;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            let part = u64::from(b & 0x7F);
            if shift == 63 && part > 1 {
                return None;
            }
            v |= part << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }

    fn usize(&mut self) -> Option<usize> {
        usize::try_from(self.varint()?).ok()
    }
}

// ---------------------------------------------------------------------------------------------
// Tables (ISO/IEC 11172-3 Annex B, ISO/IEC 13818-3)
// ---------------------------------------------------------------------------------------------

/// Sampling rates by combined index: MPEG-1 0..2, MPEG-2 3..5, MPEG-2.5 6..8.
pub(crate) const SR_HZ: [u32; 9] = [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];
const KBPS_V1: [u32; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
const KBPS_V2: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// Long-block scalefactor band boundaries (in lines) per combined sampling-rate index.
pub(crate) const SFB_LONG: [[u16; 23]; 9] = [
    [0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342, 418, 576],
    [0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576],
    [0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448, 550, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332, 394, 464, 540, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 12, 24, 36, 48, 60, 72, 88, 108, 132, 160, 192, 232, 280, 336, 400, 476, 566, 568, 570, 572, 574, 576],
];

/// MPEG-1 `scalefac_compress` -> (slen1, slen2).
const SLEN1: [u8; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
const SLEN2: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

/// MPEG-2 LSF `nr_of_sfb_block[table][block number][partition]`.
const NR_SFB: [[[u8; 4]; 3]; 6] = [
    [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
    [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
    [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
    [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
    [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
    [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
];

const LINBITS: [u8; 32] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11, 13];

pub(crate) struct HuffTab {
    pub(crate) dim: usize,
    pub(crate) codes: &'static [u16],
    pub(crate) lens: &'static [u8],
}

macro_rules! ht {
    ($dim:expr, $c:expr, $l:expr) => {
        HuffTab { dim: $dim, codes: &$c, lens: &$l }
    };
}

const T1C: [u16; 4] = [1, 1, 1, 0];
const T1L: [u8; 4] = [1, 3, 2, 3];
const T2C: [u16; 9] = [1, 2, 1, 3, 1, 1, 3, 2, 0];
const T2L: [u8; 9] = [1, 3, 6, 3, 3, 5, 5, 5, 6];
const T3C: [u16; 9] = [3, 2, 1, 1, 1, 1, 3, 2, 0];
const T3L: [u8; 9] = [2, 2, 6, 3, 2, 5, 5, 5, 6];
const T5C: [u16; 16] = [1, 2, 6, 5, 3, 1, 4, 4, 7, 5, 7, 1, 6, 1, 1, 0];
const T5L: [u8; 16] = [1, 3, 6, 7, 3, 3, 6, 7, 6, 6, 7, 8, 7, 6, 7, 8];
const T6C: [u16; 16] = [7, 3, 5, 1, 6, 2, 3, 2, 5, 4, 4, 1, 3, 3, 2, 0];
const T6L: [u8; 16] = [3, 3, 5, 7, 3, 2, 4, 5, 4, 4, 5, 6, 6, 5, 6, 7];
const T7C: [u16; 36] = [
    1, 2, 10, 19, 16, 10, 3, 3, 7, 10, 5, 3, 11, 4, 13, 17, 8, 4, 12, 11, 18, 15, 11, 2, 7, 6, 9, 14, 3, 1, 6, 4, 5, 3, 2, 0,
];
const T7L: [u8; 36] = [
    1, 3, 6, 8, 8, 9, 3, 4, 6, 7, 7, 8, 6, 5, 7, 8, 8, 9, 7, 7, 8, 9, 9, 9, 7, 7, 8, 9, 9, 10, 8, 8, 9, 10, 10, 10,
];
const T8C: [u16; 36] = [
    3, 4, 6, 18, 12, 5, 5, 1, 2, 16, 9, 3, 7, 3, 5, 14, 7, 3, 19, 17, 15, 13, 10, 4, 13, 5, 8, 11, 5, 1, 12, 4, 4, 1, 1, 0,
];
const T8L: [u8; 36] = [
    2, 3, 6, 8, 8, 9, 3, 2, 4, 8, 8, 8, 6, 4, 6, 8, 8, 9, 8, 8, 8, 9, 9, 10, 8, 7, 8, 9, 10, 10, 9, 8, 9, 9, 11, 11,
];
const T9C: [u16; 36] = [
    7, 5, 9, 14, 15, 7, 6, 4, 5, 5, 6, 7, 7, 6, 8, 8, 8, 5, 15, 6, 9, 10, 5, 1, 11, 7, 9, 6, 4, 1, 14, 4, 6, 2, 6, 0,
];
const T9L: [u8; 36] = [
    3, 3, 5, 6, 8, 9, 3, 3, 4, 5, 6, 8, 4, 4, 5, 6, 7, 8, 6, 5, 6, 7, 7, 8, 7, 6, 7, 7, 8, 9, 8, 7, 8, 8, 9, 9,
];
const T10C: [u16; 64] = [
    1, 2, 10, 23, 35, 30, 12, 17, 3, 3, 8, 12, 18, 21, 12, 7, 11, 9, 15, 21, 32, 40, 19, 6, 14, 13, 22, 34, 46, 23, 18, 7, 20,
    19, 33, 47, 27, 22, 9, 3, 31, 22, 41, 26, 21, 20, 5, 3, 14, 13, 10, 11, 16, 6, 5, 1, 9, 8, 7, 8, 4, 4, 2, 0,
];
const T10L: [u8; 64] = [
    1, 3, 6, 8, 9, 9, 9, 10, 3, 4, 6, 7, 8, 9, 8, 8, 6, 6, 7, 8, 9, 10, 9, 9, 7, 7, 8, 9, 10, 10, 9, 10, 8, 8, 9, 10, 10, 10,
    10, 10, 9, 9, 10, 10, 11, 11, 10, 11, 8, 8, 9, 10, 10, 10, 11, 11, 9, 8, 9, 10, 10, 11, 11, 11,
];
const T11C: [u16; 64] = [
    3, 4, 10, 24, 34, 33, 21, 15, 5, 3, 4, 10, 32, 17, 11, 10, 11, 7, 13, 18, 30, 31, 20, 5, 25, 11, 19, 59, 27, 18, 12, 5,
    35, 33, 31, 58, 30, 16, 7, 5, 28, 26, 32, 19, 17, 15, 8, 14, 14, 12, 9, 13, 14, 9, 4, 1, 11, 4, 6, 6, 6, 3, 2, 0,
];
const T11L: [u8; 64] = [
    2, 3, 5, 7, 8, 9, 8, 9, 3, 3, 4, 6, 8, 8, 7, 8, 5, 5, 6, 7, 8, 9, 8, 8, 7, 6, 7, 9, 8, 10, 8, 9, 8, 8, 8, 9, 9, 10, 9,
    10, 8, 8, 9, 10, 10, 11, 10, 11, 8, 7, 7, 8, 9, 10, 10, 10, 8, 7, 8, 9, 10, 10, 10, 10,
];
const T12C: [u16; 64] = [
    9, 6, 16, 33, 41, 39, 38, 26, 7, 5, 6, 9, 23, 16, 26, 11, 17, 7, 11, 14, 21, 30, 10, 7, 17, 10, 15, 12, 18, 28, 14, 5,
    32, 13, 22, 19, 18, 16, 9, 5, 40, 17, 31, 29, 17, 13, 4, 2, 27, 12, 11, 15, 10, 7, 4, 1, 27, 12, 8, 12, 6, 3, 1, 0,
];
const T12L: [u8; 64] = [
    4, 3, 5, 7, 8, 9, 9, 9, 3, 3, 4, 5, 7, 7, 8, 8, 5, 4, 5, 6, 7, 8, 7, 8, 6, 5, 6, 6, 7, 8, 8, 8, 7, 6, 7, 7, 8, 8, 8, 9,
    8, 7, 8, 8, 8, 9, 8, 9, 8, 7, 7, 8, 8, 9, 9, 10, 9, 8, 8, 9, 9, 9, 9, 10,
];
const T13C: [u16; 256] = [
    1, 5, 14, 21, 34, 51, 46, 71, 42, 52, 68, 52, 67, 44, 43, 19, 3, 4, 12, 19, 31, 26, 44, 33, 31, 24, 32, 24, 31, 35, 22,
    14, 15, 13, 23, 36, 59, 49, 77, 65, 29, 40, 30, 40, 27, 33, 42, 16, 22, 20, 37, 61, 56, 79, 73, 64, 43, 76, 56, 37, 26,
    31, 25, 14, 35, 16, 60, 57, 97, 75, 114, 91, 54, 73, 55, 41, 48, 53, 23, 24, 58, 27, 50, 96, 76, 70, 93, 84, 77, 58, 79,
    29, 74, 49, 41, 17, 47, 45, 78, 74, 115, 94, 90, 79, 69, 83, 71, 50, 59, 38, 36, 15, 72, 34, 56, 95, 92, 85, 91, 90, 86,
    73, 77, 65, 51, 44, 43, 42, 43, 20, 30, 44, 55, 78, 72, 87, 78, 61, 46, 54, 37, 30, 20, 16, 53, 25, 41, 37, 44, 59, 54,
    81, 66, 76, 57, 54, 37, 18, 39, 11, 35, 33, 31, 57, 42, 82, 72, 80, 47, 58, 55, 21, 22, 26, 38, 22, 53, 25, 23, 38, 70,
    60, 51, 36, 55, 26, 34, 23, 27, 14, 9, 7, 34, 32, 28, 39, 49, 75, 30, 52, 48, 40, 52, 28, 18, 17, 9, 5, 45, 21, 34, 64,
    56, 50, 49, 45, 31, 19, 12, 15, 10, 7, 6, 3, 48, 23, 20, 39, 36, 35, 53, 21, 16, 23, 13, 10, 6, 1, 4, 2, 16, 15, 17, 27,
    25, 20, 29, 11, 17, 12, 16, 8, 1, 1, 0, 1,
];
const T13L: [u8; 256] = [
    1, 4, 6, 7, 8, 9, 9, 10, 9, 10, 11, 11, 12, 12, 13, 13, 3, 4, 6, 7, 8, 8, 9, 9, 9, 9, 10, 10, 11, 12, 12, 12, 6, 6, 7,
    8, 9, 9, 10, 10, 9, 10, 10, 11, 11, 12, 13, 13, 7, 7, 8, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 13, 13, 8, 7, 9, 9,
    10, 10, 11, 11, 10, 11, 11, 12, 12, 13, 13, 14, 9, 8, 9, 10, 10, 10, 11, 11, 11, 11, 12, 11, 13, 13, 14, 14, 9, 9, 10,
    10, 11, 11, 11, 11, 11, 12, 12, 12, 13, 13, 14, 14, 10, 9, 10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 14, 16, 16, 9,
    8, 9, 10, 10, 11, 11, 12, 12, 12, 12, 13, 13, 14, 15, 15, 10, 9, 10, 10, 11, 11, 11, 13, 12, 13, 13, 14, 14, 14, 16,
    15, 10, 10, 10, 11, 11, 12, 12, 13, 12, 13, 14, 13, 14, 15, 16, 17, 11, 10, 10, 11, 12, 12, 12, 12, 13, 13, 13, 14,
    15, 15, 15, 16, 11, 11, 11, 12, 12, 13, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16, 12, 11, 12, 13, 13, 13, 14, 14, 14,
    14, 14, 15, 16, 15, 16, 16, 13, 12, 12, 13, 13, 13, 15, 14, 14, 17, 15, 15, 15, 17, 16, 16, 12, 12, 13, 14, 14, 14,
    15, 14, 15, 15, 16, 16, 19, 18, 19, 16,
];
const T15C: [u16; 256] = [
    7, 12, 18, 53, 47, 76, 124, 108, 89, 123, 108, 119, 107, 81, 122, 63, 13, 5, 16, 27, 46, 36, 61, 51, 42, 70, 52, 83, 65,
    41, 59, 36, 19, 17, 15, 24, 41, 34, 59, 48, 40, 64, 50, 78, 62, 80, 56, 33, 29, 28, 25, 43, 39, 63, 55, 93, 76, 59, 93,
    72, 54, 75, 50, 29, 52, 22, 42, 40, 67, 57, 95, 79, 72, 57, 89, 69, 49, 66, 46, 27, 77, 37, 35, 66, 58, 52, 91, 74, 62,
    48, 79, 63, 90, 62, 40, 38, 125, 32, 60, 56, 50, 92, 78, 65, 55, 87, 71, 51, 73, 51, 70, 30, 109, 53, 49, 94, 88, 75,
    66, 122, 91, 73, 56, 42, 64, 44, 21, 25, 90, 43, 41, 77, 73, 63, 56, 92, 77, 66, 47, 67, 48, 53, 36, 20, 71, 34, 67, 60,
    58, 49, 88, 76, 67, 106, 71, 54, 38, 39, 23, 15, 109, 53, 51, 47, 90, 82, 58, 57, 48, 72, 57, 41, 23, 27, 62, 9, 86, 42,
    40, 37, 70, 64, 52, 43, 70, 55, 42, 25, 29, 18, 11, 11, 118, 68, 30, 55, 50, 46, 74, 65, 49, 39, 24, 16, 22, 13, 14, 7,
    91, 44, 39, 38, 34, 63, 52, 45, 31, 52, 28, 19, 14, 8, 9, 3, 123, 60, 58, 53, 47, 43, 32, 22, 37, 24, 17, 12, 15, 10,
    2, 1, 71, 37, 34, 30, 28, 20, 17, 26, 21, 16, 10, 6, 8, 6, 2, 0,
];
const T15L: [u8; 256] = [
    3, 4, 5, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11, 12, 13, 4, 3, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11, 5, 5, 5, 6,
    7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 6, 6, 6, 7, 7, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 7, 6, 7, 7, 8, 8, 9, 9,
    9, 9, 10, 10, 10, 11, 11, 11, 8, 7, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 11, 11, 11, 12, 9, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10,
    10, 11, 11, 12, 12, 9, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 12, 9, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11,
    11, 12, 12, 12, 9, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 10, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11,
    11, 12, 13, 12, 10, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 13, 11, 10, 9, 10, 10, 10, 11, 11, 11, 11, 11,
    11, 12, 12, 13, 13, 11, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 12, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 13, 13, 12, 13, 12, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 13,
];
const T16C: [u16; 256] = [
    1, 5, 14, 44, 74, 63, 110, 93, 172, 149, 138, 242, 225, 195, 376, 17, 3, 4, 12, 20, 35, 62, 53, 47, 83, 75, 68, 119,
    201, 107, 207, 9, 15, 13, 23, 38, 67, 58, 103, 90, 161, 72, 127, 117, 110, 209, 206, 16, 45, 21, 39, 69, 64, 114, 99,
    87, 158, 140, 252, 212, 199, 387, 365, 26, 75, 36, 68, 65, 115, 101, 179, 164, 155, 264, 246, 226, 395, 382, 362, 9,
    66, 30, 59, 56, 102, 185, 173, 265, 142, 253, 232, 400, 388, 378, 445, 16, 111, 54, 52, 100, 184, 178, 160, 133, 257,
    244, 228, 217, 385, 366, 715, 10, 98, 48, 91, 88, 165, 157, 148, 261, 248, 407, 397, 372, 380, 889, 884, 8, 85, 84, 81,
    159, 156, 143, 260, 249, 427, 401, 392, 383, 727, 713, 708, 7, 154, 76, 73, 141, 131, 256, 245, 426, 406, 394, 384,
    735, 359, 710, 352, 11, 139, 129, 67, 125, 247, 233, 229, 219, 393, 743, 737, 720, 885, 882, 439, 4, 243, 120, 118,
    115, 227, 223, 396, 746, 742, 736, 721, 712, 706, 223, 436, 6, 202, 224, 222, 218, 216, 389, 386, 381, 364, 888, 443,
    707, 440, 437, 1728, 4, 747, 211, 210, 208, 370, 379, 734, 723, 714, 1735, 883, 877, 876, 3459, 865, 2, 377, 369, 102,
    187, 726, 722, 358, 711, 709, 866, 1734, 871, 3458, 870, 434, 0, 12, 10, 7, 11, 10, 17, 11, 9, 13, 12, 10, 7, 5, 3, 1,
    3,
];
const T16L: [u8; 256] = [
    1, 4, 6, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 13, 9, 3, 4, 6, 7, 8, 9, 9, 9, 10, 10, 10, 11, 12, 11, 12, 8, 6, 6, 7,
    8, 9, 9, 10, 10, 11, 10, 11, 11, 11, 12, 12, 9, 8, 7, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12, 12, 13, 13, 10, 9, 8, 9, 9,
    10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 9, 9, 8, 9, 9, 10, 11, 11, 12, 11, 12, 12, 13, 13, 13, 14, 10, 10, 9, 9,
    10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 14, 10, 10, 9, 10, 10, 11, 11, 11, 12, 12, 13, 13, 13, 13, 15, 15, 10, 10,
    10, 10, 11, 11, 11, 12, 12, 13, 13, 13, 13, 14, 14, 14, 10, 11, 10, 10, 11, 11, 12, 12, 13, 13, 13, 13, 14, 13, 14,
    13, 11, 11, 11, 10, 11, 12, 12, 12, 12, 13, 14, 14, 14, 15, 15, 14, 10, 12, 11, 11, 11, 12, 12, 13, 14, 14, 14, 14,
    14, 14, 13, 14, 11, 12, 12, 12, 12, 12, 13, 13, 13, 13, 15, 14, 14, 14, 14, 16, 11, 14, 12, 12, 12, 13, 13, 14, 14,
    14, 16, 15, 15, 15, 17, 15, 11, 13, 13, 11, 12, 14, 14, 13, 14, 14, 15, 16, 15, 17, 15, 14, 11, 9, 8, 8, 9, 9, 10, 10,
    10, 11, 11, 11, 11, 11, 11, 11, 8,
];
const T24C: [u16; 256] = [
    15, 13, 46, 80, 146, 262, 248, 434, 426, 669, 653, 649, 621, 517, 1032, 88, 14, 12, 21, 38, 71, 130, 122, 216, 209,
    198, 327, 345, 319, 297, 279, 42, 47, 22, 41, 74, 68, 128, 120, 221, 207, 194, 182, 340, 315, 295, 541, 18, 81, 39, 75,
    70, 134, 125, 116, 220, 204, 190, 178, 325, 311, 293, 271, 16, 147, 72, 69, 135, 127, 118, 112, 210, 200, 188, 352,
    323, 306, 285, 540, 14, 263, 66, 129, 126, 119, 114, 214, 202, 192, 180, 341, 317, 301, 281, 262, 12, 249, 123, 121,
    117, 113, 215, 206, 195, 185, 347, 330, 308, 291, 272, 520, 10, 435, 115, 111, 109, 211, 203, 196, 187, 353, 332, 313,
    298, 283, 531, 381, 17, 427, 212, 208, 205, 201, 193, 186, 177, 169, 320, 303, 286, 268, 514, 377, 16, 335, 199, 197,
    191, 189, 181, 174, 333, 321, 305, 289, 275, 521, 379, 371, 11, 668, 184, 183, 179, 175, 344, 331, 314, 304, 290, 277,
    530, 383, 373, 366, 10, 652, 346, 171, 168, 164, 318, 309, 299, 287, 276, 263, 513, 375, 368, 362, 6, 648, 322, 316,
    312, 307, 302, 292, 284, 269, 261, 512, 376, 370, 364, 359, 4, 620, 300, 296, 294, 288, 282, 273, 266, 515, 380, 374,
    369, 365, 361, 357, 2, 1033, 280, 278, 274, 267, 264, 259, 382, 378, 372, 367, 363, 360, 358, 356, 0, 43, 20, 19, 17,
    15, 13, 11, 9, 7, 6, 4, 7, 5, 3, 1, 3,
];
const T24L: [u8; 256] = [
    4, 4, 6, 7, 8, 9, 9, 10, 10, 11, 11, 11, 11, 11, 12, 9, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 10, 10, 10, 10, 10, 8, 6, 5, 6, 7,
    7, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 7, 7, 6, 7, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 7, 8, 7, 7, 8, 8, 8, 8, 9, 9,
    9, 10, 10, 10, 10, 11, 7, 9, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 7, 9, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10,
    10, 10, 11, 7, 10, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 8, 10, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 11,
    11, 8, 10, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 8, 11, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11,
    8, 11, 10, 9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 8, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11,
    11, 8, 11, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 8, 12, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11,
    11, 11, 11, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 4,
];
/// Count1 table A (quadruples, index = v*8 + w*4 + x*2 + y). Table B is the 4-bit code `15 - index`.
const TAC: [u16; 16] = [1, 5, 4, 5, 6, 5, 4, 4, 7, 3, 6, 0, 7, 2, 3, 1];
const TAL: [u8; 16] = [1, 4, 4, 5, 4, 6, 5, 6, 4, 5, 5, 6, 5, 6, 6, 6];

/// Distinct code tables: 15 pair tables, then count1 table A at index 15.
pub(crate) static HT: [HuffTab; 16] = [
    ht!(2, T1C, T1L),
    ht!(3, T2C, T2L),
    ht!(3, T3C, T3L),
    ht!(4, T5C, T5L),
    ht!(4, T6C, T6L),
    ht!(6, T7C, T7L),
    ht!(6, T8C, T8L),
    ht!(6, T9C, T9L),
    ht!(8, T10C, T10L),
    ht!(8, T11C, T11L),
    ht!(8, T12C, T12L),
    ht!(16, T13C, T13L),
    ht!(16, T15C, T15L),
    ht!(16, T16C, T16L),
    ht!(16, T24C, T24L),
    ht!(4, TAC, TAL),
];
const QUAD_A: usize = 15;

/// `table_select` -> `Some(None)` for table 0 (all zero), `Some(Some(slot))` for a code table,
/// `None` for the unused tables 4 and 14.
fn tab_slot(t: u8) -> Option<Option<usize>> {
    Some(Some(match t {
        0 => return Some(None),
        1 => 0,
        2 => 1,
        3 => 2,
        5 => 3,
        6 => 4,
        7 => 5,
        8 => 6,
        9 => 7,
        10 => 8,
        11 => 9,
        12 => 10,
        13 => 11,
        15 => 12,
        16..=23 => 13,
        24..=31 => 14,
        _ => return None,
    }))
}

/// Binary decoding tree of a prefix code. Child 0 = absent, bit 15 set = leaf.
pub(crate) struct Tree {
    nodes: Vec<[u16; 2]>,
}

impl Tree {
    /// `None` when the code is not prefix-free.
    pub(crate) fn build(codes: &[u16], lens: &[u8]) -> Option<Tree> {
        let mut nodes: Vec<[u16; 2]> = vec![[0, 0]];
        for (sym, (&c, &l)) in codes.iter().zip(lens).enumerate() {
            if l == 0 || l > 24 || u32::from(c) >> l != 0 {
                return None;
            }
            let mut cur = 0usize;
            for i in (0..l).rev() {
                let b = ((u32::from(c) >> i) & 1) as usize;
                let child = nodes[cur][b];
                if i == 0 {
                    if child != 0 {
                        return None;
                    }
                    nodes[cur][b] = 0x8000 | sym as u16;
                } else if child == 0 {
                    nodes.push([0, 0]);
                    let idx = (nodes.len() - 1) as u16;
                    nodes[cur][b] = idx;
                    cur = usize::from(idx);
                } else if child & 0x8000 != 0 {
                    return None;
                } else {
                    cur = usize::from(child);
                }
            }
        }
        Some(Tree { nodes })
    }

    fn decode(&self, r: &mut BitReader) -> Option<usize> {
        let w = r.peek32();
        let mut cur = 0usize;
        for i in 0..32 {
            let b = ((w >> (31 - i)) & 1) as usize;
            let c = self.nodes[cur][b];
            if c == 0 {
                return None;
            }
            if c & 0x8000 != 0 {
                r.skip(i + 1)?;
                return Some(usize::from(c & 0x7FFF));
            }
            cur = usize::from(c);
        }
        None
    }
}

pub(crate) fn trees() -> &'static [Option<Tree>] {
    static TREES: OnceLock<Vec<Option<Tree>>> = OnceLock::new();
    TREES.get_or_init(|| HT.iter().map(|t| Tree::build(t.codes, t.lens)).collect())
}

// ---------------------------------------------------------------------------------------------
// Frame header and side information
// ---------------------------------------------------------------------------------------------

/// A parsed Layer III frame header.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hdr {
    pub(crate) raw: u32,
    pub(crate) lsf: bool,
    /// Combined sampling-rate index into [`SR_HZ`].
    pub(crate) sr: usize,
    pub(crate) crc: bool,
    pub(crate) len: usize,
    pub(crate) side: usize,
    pub(crate) nch: usize,
    pub(crate) ngr: usize,
    pub(crate) mode: u8,
    pub(crate) mode_ext: u8,
}

impl Hdr {
    /// Bytes before the main-data area: header, CRC and side information.
    pub(crate) fn head_len(&self) -> usize {
        4 + if self.crc { 2 } else { 0 } + self.side
    }

    /// Fields that must stay constant inside a run: sync, version, layer and sampling rate.
    fn key(&self) -> u32 {
        self.raw & 0xFFFE_0C00
    }
}

/// Parses a Layer III header (free format, reserved and bad values are rejected).
pub(crate) fn parse_hdr(b: &[u8]) -> Option<Hdr> {
    let raw = u32::from_be_bytes(b.get(..4)?.try_into().ok()?);
    if raw >> 21 != 0x7FF {
        return None;
    }
    let ver = (raw >> 19) & 3;
    if ver == 1 || (raw >> 17) & 3 != 1 {
        return None;
    }
    let bri = ((raw >> 12) & 15) as usize;
    let sri = ((raw >> 10) & 3) as usize;
    if bri == 0 || bri == 15 || sri == 3 {
        return None;
    }
    let lsf = ver != 3;
    let sr = sri + match ver {
        3 => 0,
        2 => 3,
        _ => 6,
    };
    let pad = ((raw >> 9) & 1) as usize;
    let mode = ((raw >> 6) & 3) as u8;
    let nch = if mode == 3 { 1 } else { 2 };
    let kbps = if lsf { KBPS_V2[bri] } else { KBPS_V1[bri] };
    let len = ((if lsf { 72 } else { 144 }) * kbps * 1000 / SR_HZ[sr]) as usize + pad;
    let side = match (lsf, nch) {
        (false, 1) => 17,
        (false, _) => 32,
        (true, 1) => 9,
        (true, _) => 17,
    };
    let h = Hdr {
        raw,
        lsf,
        sr,
        crc: (raw >> 16) & 1 == 0,
        len,
        side,
        nch,
        ngr: if lsf { 1 } else { 2 },
        mode,
        mode_ext: ((raw >> 4) & 3) as u8,
    };
    if h.len < h.head_len() {
        return None;
    }
    Some(h)
}

/// Side information of one granule and channel.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Gc {
    pub(crate) p23: u16,
    pub(crate) big: u16,
    pub(crate) gain: u8,
    pub(crate) sfc: u16,
    pub(crate) wsf: bool,
    pub(crate) bt: u8,
    pub(crate) mixed: bool,
    pub(crate) ts: [u8; 3],
    pub(crate) sbg: [u8; 3],
    pub(crate) r0: u8,
    pub(crate) r1: u8,
    pub(crate) pre: bool,
    pub(crate) scale: bool,
    pub(crate) c1t: bool,
}

/// Side information of one frame.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Side {
    pub(crate) mdb: u16,
    pub(crate) private: u8,
    pub(crate) scfsi: [u8; 2],
    pub(crate) g: [[Gc; 2]; 2],
}

fn private_bits(h: &Hdr) -> u32 {
    match (h.lsf, h.nch) {
        (false, 1) => 5,
        (false, _) => 3,
        (true, 1) => 1,
        (true, _) => 2,
    }
}

/// Reads the side information (`b` holds exactly `h.side` bytes). Every bit is a field, so
/// [`write_side`] reproduces the input exactly.
pub(crate) fn read_side(h: &Hdr, b: &[u8]) -> Option<Side> {
    let mut r = BitReader::new(b, 0, h.side * 8);
    let mut s = Side { mdb: r.bits(if h.lsf { 8 } else { 9 })? as u16, ..Side::default() };
    s.private = r.bits(private_bits(h))? as u8;
    if !h.lsf {
        for ch in 0..h.nch {
            s.scfsi[ch] = r.bits(4)? as u8;
        }
    }
    for gr in 0..h.ngr {
        for ch in 0..h.nch {
            let g = &mut s.g[gr][ch];
            g.p23 = r.bits(12)? as u16;
            g.big = r.bits(9)? as u16;
            g.gain = r.bits(8)? as u8;
            g.sfc = r.bits(if h.lsf { 9 } else { 4 })? as u16;
            g.wsf = r.bits(1)? == 1;
            if g.wsf {
                g.bt = r.bits(2)? as u8;
                g.mixed = r.bits(1)? == 1;
                g.ts[0] = r.bits(5)? as u8;
                g.ts[1] = r.bits(5)? as u8;
                for k in 0..3 {
                    g.sbg[k] = r.bits(3)? as u8;
                }
            } else {
                for k in 0..3 {
                    g.ts[k] = r.bits(5)? as u8;
                }
                g.r0 = r.bits(4)? as u8;
                g.r1 = r.bits(3)? as u8;
            }
            if !h.lsf {
                g.pre = r.bits(1)? == 1;
            }
            g.scale = r.bits(1)? == 1;
            g.c1t = r.bits(1)? == 1;
        }
    }
    (r.left() == 0).then_some(s)
}

pub(crate) fn write_side(h: &Hdr, s: &Side, w: &mut BitWriter) {
    w.put(u32::from(s.mdb), if h.lsf { 8 } else { 9 });
    w.put(u32::from(s.private), private_bits(h));
    if !h.lsf {
        for ch in 0..h.nch {
            w.put(u32::from(s.scfsi[ch]), 4);
        }
    }
    for gr in 0..h.ngr {
        for ch in 0..h.nch {
            let g = &s.g[gr][ch];
            w.put(u32::from(g.p23), 12);
            w.put(u32::from(g.big), 9);
            w.put(u32::from(g.gain), 8);
            w.put(u32::from(g.sfc), if h.lsf { 9 } else { 4 });
            w.put(u32::from(g.wsf), 1);
            if g.wsf {
                w.put(u32::from(g.bt), 2);
                w.put(u32::from(g.mixed), 1);
                w.put(u32::from(g.ts[0]), 5);
                w.put(u32::from(g.ts[1]), 5);
                for k in 0..3 {
                    w.put(u32::from(g.sbg[k]), 3);
                }
            } else {
                for k in 0..3 {
                    w.put(u32::from(g.ts[k]), 5);
                }
                w.put(u32::from(g.r0), 4);
                w.put(u32::from(g.r1), 3);
            }
            if !h.lsf {
                w.put(u32::from(g.pre), 1);
            }
            w.put(u32::from(g.scale), 1);
            w.put(u32::from(g.c1t), 1);
        }
    }
}

fn lsf_slen(sfc: u16, istereo: bool) -> ([u8; 4], usize) {
    let sfc = u32::from(sfc);
    let (s, t) = if !istereo {
        if sfc < 400 {
            ([(sfc >> 4) / 5, (sfc >> 4) % 5, (sfc & 15) >> 2, sfc & 3], 0)
        } else if sfc < 500 {
            let v = sfc - 400;
            ([(v >> 2) / 5, (v >> 2) % 5, v & 3, 0], 1)
        } else {
            let v = sfc - 500;
            ([v / 3, v % 3, 0, 0], 2)
        }
    } else {
        let v = sfc >> 1;
        if v < 180 {
            ([v / 36, (v % 36) / 6, (v % 36) % 6, 0], 3)
        } else if v < 244 {
            let v = v - 180;
            ([(v & 63) >> 4, (v & 15) >> 2, v & 3, 0], 4)
        } else {
            let v = v - 244;
            ([v / 3, v % 3, 0, 0], 5)
        }
    };
    (s.map(|x| x as u8), t)
}

/// Widths (bits) of the transmitted scalefactors of one granule/channel, in bitstream order.
/// Zero-width scalefactors are not transmitted and are left out. Returns the count.
pub(crate) fn scf_widths(h: &Hdr, s: &Side, gr: usize, ch: usize, out: &mut [u8; 40]) -> usize {
    let g = &s.g[gr][ch];
    let short = g.wsf && g.bt == 2;
    let mut n = 0usize;
    let mut push = |w: u8, k: u8| {
        if w > 0 {
            for _ in 0..k {
                out[n] = w;
                n += 1;
            }
        }
    };
    if !h.lsf {
        let (s1, s2) = (SLEN1[usize::from(g.sfc & 15)], SLEN2[usize::from(g.sfc & 15)]);
        if short {
            if g.mixed {
                push(s1, 8);
                push(s1, 9);
                push(s2, 18);
            } else {
                push(s1, 18);
                push(s2, 18);
            }
        } else {
            for (grp, (k, w)) in [(6u8, s1), (5, s1), (5, s2), (5, s2)].into_iter().enumerate() {
                if gr == 1 && (s.scfsi[ch] >> (3 - grp)) & 1 == 1 {
                    continue;
                }
                push(w, k);
            }
        }
    } else {
        let istereo = ch == 1 && h.mode == 1 && h.mode_ext & 1 == 1;
        let (slen, tab) = lsf_slen(g.sfc, istereo);
        let bn = if short {
            if g.mixed {
                2
            } else {
                1
            }
        } else {
            0
        };
        for p in 0..4 {
            push(slen[p], NR_SFB[tab][bn][p]);
        }
    }
    n
}

/// Ends of Huffman regions 0 and 1 (lines), capped at `2 * big_values`.
fn regions(h: &Hdr, g: &Gc) -> (usize, usize) {
    let bv2 = usize::from(g.big) * 2;
    let tab = &SFB_LONG[h.sr];
    let (a, b) = if g.wsf {
        let a = if g.bt == 2 {
            if h.sr == 8 {
                72
            } else {
                36
            }
        } else {
            usize::from(tab[8])
        };
        (a, 576)
    } else {
        let i0 = (usize::from(g.r0) + 1).min(22);
        let i1 = (usize::from(g.r0) + usize::from(g.r1) + 2).min(22);
        (usize::from(tab[i0]), usize::from(tab[i1]))
    };
    (a.min(bv2), b.min(bv2))
}

// ---------------------------------------------------------------------------------------------
// Huffman coding of the quantized lines
// ---------------------------------------------------------------------------------------------

fn read_pair(r: &mut BitReader, t: u8, q: &mut Vec<i32>) -> Option<()> {
    let Some(slot) = tab_slot(t)? else {
        q.push(0);
        q.push(0);
        return Some(());
    };
    let dim = HT[slot].dim;
    let lin = u32::from(LINBITS[usize::from(t)]);
    let sym = trees()[slot].as_ref()?.decode(r)?;
    let mut x = (sym / dim) as i32;
    let mut y = (sym % dim) as i32;
    if lin > 0 && x == 15 {
        x += r.bits(lin)? as i32;
    }
    if x != 0 && r.bits(1)? == 1 {
        x = -x;
    }
    if lin > 0 && y == 15 {
        y += r.bits(lin)? as i32;
    }
    if y != 0 && r.bits(1)? == 1 {
        y = -y;
    }
    q.push(x);
    q.push(y);
    Some(())
}

/// Splits a magnitude into (table symbol, escape value).
fn split_mag(a: u32, lin: u32, dim: usize) -> Option<(usize, u32)> {
    if lin == 0 {
        ((a as usize) < dim).then_some((a as usize, 0))
    } else if a < 15 {
        Some((a as usize, 0))
    } else {
        let e = a - 15;
        (e >> lin == 0).then_some((15, e))
    }
}

fn write_pair(w: &mut BitWriter, t: u8, x: i32, y: i32) -> Option<()> {
    let Some(slot) = tab_slot(t)? else {
        return (x == 0 && y == 0).then_some(());
    };
    let ht = &HT[slot];
    let lin = u32::from(LINBITS[usize::from(t)]);
    let (ax, ay) = (x.unsigned_abs(), y.unsigned_abs());
    let (hx, ex) = split_mag(ax, lin, ht.dim)?;
    let (hy, ey) = split_mag(ay, lin, ht.dim)?;
    let idx = hx * ht.dim + hy;
    w.put(u32::from(ht.codes[idx]), u32::from(ht.lens[idx]));
    if lin > 0 && hx == 15 {
        w.put(ex, lin);
    }
    if ax != 0 {
        w.put(u32::from(x < 0), 1);
    }
    if lin > 0 && hy == 15 {
        w.put(ey, lin);
    }
    if ay != 0 {
        w.put(u32::from(y < 0), 1);
    }
    Some(())
}

fn read_quad(r: &mut BitReader, c1t: bool, q: &mut Vec<i32>) -> Option<()> {
    let idx = if c1t { 15 - r.bits(4)? as usize } else { trees()[QUAD_A].as_ref()?.decode(r)? };
    for k in 0..4 {
        let mut v = ((idx >> (3 - k)) & 1) as i32;
        if v != 0 && r.bits(1)? == 1 {
            v = -1;
        }
        q.push(v);
    }
    Some(())
}

fn write_quad(w: &mut BitWriter, c1t: bool, v: &[i32]) -> Option<()> {
    let mut idx = 0usize;
    for &x in v {
        if !(-1..=1).contains(&x) {
            return None;
        }
        idx = (idx << 1) | usize::from(x != 0);
    }
    if c1t {
        w.put(15 - idx as u32, 4);
    } else {
        w.put(u32::from(TAC[idx]), u32::from(TAL[idx]));
    }
    for &x in v {
        if x != 0 {
            w.put(u32::from(x < 0), 1);
        }
    }
    Some(())
}

/// One granule/channel of unpacked main data. The lines live in a shared buffer at `off`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gr {
    pub(crate) scf: [u8; 40],
    pub(crate) nscf: u8,
    /// Coded lines: `2 * big_values + 4 * c1`.
    pub(crate) n: u16,
    pub(crate) c1: u8,
    pub(crate) off: usize,
}

impl Default for Gr {
    fn default() -> Self {
        Gr { scf: [0; 40], nscf: 0, n: 0, c1: 0, off: 0 }
    }
}

/// Parses one granule/channel; `r` must end exactly at the end of its `part2_3_length`.
pub(crate) fn read_gr(r: &mut BitReader, h: &Hdr, s: &Side, gr: usize, ch: usize, q: &mut Vec<i32>) -> Option<Gr> {
    let g = &s.g[gr][ch];
    if g.big > 288 {
        return None;
    }
    let mut widths = [0u8; 40];
    let nw = scf_widths(h, s, gr, ch, &mut widths);
    let mut out = Gr { nscf: nw as u8, off: q.len(), ..Gr::default() };
    for k in 0..nw {
        out.scf[k] = r.bits(u32::from(widths[k]))? as u8;
    }
    let bv2 = usize::from(g.big) * 2;
    let (r1, r2) = regions(h, g);
    let mut i = 0usize;
    while i < bv2 {
        let t = g.ts[if i < r1 {
            0
        } else if i < r2 {
            1
        } else {
            2
        }];
        read_pair(r, t, q)?;
        i += 2;
    }
    let mut c1 = 0usize;
    while r.left() > 0 {
        if i + 4 > 576 {
            return None;
        }
        read_quad(r, g.c1t, q)?;
        i += 4;
        c1 += 1;
    }
    out.n = i as u16;
    out.c1 = c1 as u8;
    Some(out)
}

/// Writes one granule/channel (scalefactors and Huffman data). `q` holds its `d.n` lines.
pub(crate) fn write_gr(w: &mut BitWriter, h: &Hdr, s: &Side, gr: usize, ch: usize, d: &Gr, q: &[i32]) -> Option<()> {
    let g = &s.g[gr][ch];
    let mut widths = [0u8; 40];
    let nw = scf_widths(h, s, gr, ch, &mut widths);
    if nw != usize::from(d.nscf) || g.big > 288 {
        return None;
    }
    for k in 0..nw {
        if u32::from(d.scf[k]) >> widths[k] != 0 {
            return None;
        }
        w.put(u32::from(d.scf[k]), u32::from(widths[k]));
    }
    let bv2 = usize::from(g.big) * 2;
    let n = usize::from(d.n);
    if n != bv2 + 4 * usize::from(d.c1) || n > 576 || q.len() < n {
        return None;
    }
    let (r1, r2) = regions(h, g);
    let mut i = 0usize;
    while i < bv2 {
        let t = g.ts[if i < r1 {
            0
        } else if i < r2 {
            1
        } else {
            2
        }];
        write_pair(w, t, q[i], q[i + 1])?;
        i += 2;
    }
    while i < n {
        write_quad(w, g.c1t, &q[i..i + 4])?;
        i += 4;
    }
    Some(())
}

// ---------------------------------------------------------------------------------------------
// Scanning the file into literal runs and frame runs
// ---------------------------------------------------------------------------------------------

enum Item {
    Lit(usize, usize),
    Run(Vec<(usize, Hdr)>),
}

/// Size of an ID3v2 tag at the start of `b`, when it is one and fits.
fn id3v2_len(b: &[u8]) -> Option<usize> {
    if b.len() < 10 || &b[..3] != b"ID3" || b[3] == 0xFF || b[4] == 0xFF {
        return None;
    }
    let mut size = 0usize;
    for &x in &b[6..10] {
        if x & 0x80 != 0 {
            return None;
        }
        size = (size << 7) | usize::from(x);
    }
    let total = 10 + size + if b[5] & 0x10 != 0 { 10 } else { 0 };
    (total <= b.len()).then_some(total)
}

/// A frame at `i` that fits in `p`.
fn frame_at(p: &[u8], i: usize) -> Option<Hdr> {
    let h = parse_hdr(p.get(i..)?)?;
    (i + h.len <= p.len()).then_some(h)
}

/// A run starts at `i` when the frame there is followed by a frame with the same key (or ends
/// the input exactly).
fn run_starts(p: &[u8], i: usize) -> Option<Hdr> {
    let h = frame_at(p, i)?;
    let j = i + h.len;
    if j == p.len() {
        return Some(h);
    }
    let h2 = frame_at(p, j)?;
    (h2.key() == h.key()).then_some(h)
}

fn scan(p: &[u8]) -> Vec<Item> {
    let mut items = Vec::new();
    let mut i = 0usize;
    let mut lit = 0usize;
    while i < p.len() {
        if p[i] == b'I'
            && let Some(len) = id3v2_len(&p[i..])
        {
            i += len;
            continue;
        }
        if p[i] == 0xFF
            && let Some(h0) = run_starts(p, i)
        {
            if lit < i {
                items.push(Item::Lit(lit, i));
            }
            let key = h0.key();
            let mut frames = vec![(i, h0)];
            i += h0.len;
            while let Some(h) = frame_at(p, i) {
                if h.key() != key {
                    break;
                }
                frames.push((i, h));
                i += h.len;
            }
            items.push(Item::Run(frames));
            lit = i;
            continue;
        }
        i += 1;
    }
    if lit < p.len() {
        items.push(Item::Lit(lit, p.len()));
    }
    items
}

/// Cheap sniff for the scanner: at least 3 chained Layer III frames with the same key start in
/// the first 4 KiB of `win` (after a leading ID3v2 tag, when the window holds it).
pub fn looks_like_mp3(win: &[u8]) -> bool {
    let start = id3v2_len(win).unwrap_or_default();
    let stop = win.len().min(start.saturating_add(4096));
    let mut i = start;
    while i < stop {
        if win[i] == 0xFF
            && let Some(h0) = frame_at(win, i)
        {
            let mut j = i + h0.len;
            let mut chained = 1;
            while chained < 3 {
                match frame_at(win, j) {
                    Some(h) if h.key() == h0.key() => {
                        j += h.len;
                        chained += 1;
                    }
                    _ => break,
                }
            }
            if chained >= 3 {
                return true;
            }
        }
        i += 1;
    }
    false
}

// ---------------------------------------------------------------------------------------------
// Layouts of the magnitude stream
// ---------------------------------------------------------------------------------------------

/// Calls `f(entry, line)` for every coded line of the block's granule/channel entries, in the
/// layout order. `ents` holds (coded lines, combined sampling-rate index).
fn for_each_line(layout: Layout, ents: &[(usize, usize)], mut f: impl FnMut(usize, usize) -> Option<()>) -> Option<()> {
    match layout {
        Layout::FrameMajor | Layout::Coded => {
            for (e, &(n, _)) in ents.iter().enumerate() {
                for l in 0..n {
                    f(e, l)?;
                }
            }
        }
        Layout::BandMajor => {
            for b in 0..22 {
                for (e, &(n, sr)) in ents.iter().enumerate() {
                    let lo = usize::from(SFB_LONG[sr][b]);
                    let hi = usize::from(SFB_LONG[sr][b + 1]).min(n);
                    for l in lo..hi {
                        f(e, l)?;
                    }
                }
            }
        }
        Layout::LineMajor => {
            let maxn = ents.iter().map(|e| e.0).max().unwrap_or(0);
            for l in 0..maxn {
                for (e, &(n, _)) in ents.iter().enumerate() {
                    if l < n {
                        f(e, l)?;
                    }
                }
            }
        }
    }
    Some(())
}


// ---------------------------------------------------------------------------------------------
// Context-modelled magnitude coder (Layout::Coded)
// ---------------------------------------------------------------------------------------------

/// Adaptive probability of a 0 bit (16-bit) with a count-based rate.
#[derive(Clone, Copy)]
struct Prob {
    p: u16,
    n: u8,
}

impl Default for Prob {
    fn default() -> Self {
        Prob { p: 32768, n: 0 }
    }
}

const PROB_LIMIT: u8 = 120;

/// `floor(2^32 / d) + 1` for `d = n + 2`: `(x * RECIP[n]) >> 32 == x / d` for every 16-bit `x`.
/// The product exceeds `2^32 * x / d` by at most `x`, less than the `2^32 / d` it takes to reach
/// the next quotient. One entry per `u8`, so that the index needs no bounds check.
static RECIP: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut n = 0;
    while n < t.len() {
        t[n] = ((1u64 << 32) / (n as u64 + 2) + 1) as u32;
        n += 1;
    }
    t
};

impl Prob {
    /// `p += (target - p) / (n + 2)`, truncated toward zero, with target 65535 for a 0 bit and 0
    /// for a 1 bit. The distance to the target is `p ^ m`: both directions shrink it by an
    /// unsigned quotient, so the truncation needs no sign fix.
    #[inline]
    fn update(&mut self, bit: u32) {
        let m = if bit == 0 { 0xFFFF } else { 0 };
        let x = u32::from(self.p) ^ m;
        let q = ((u64::from(x) * u64::from(RECIP[usize::from(self.n)])) >> 32) as u32;
        self.p = ((x - q) ^ m).clamp(64, 65472) as u16;
        if self.n < PROB_LIMIT {
            self.n += 1;
        }
    }
}

/// One binary decision: the encoder codes `bit` and returns it, the decoder returns the decoded
/// bit (and ignores `bit`).
trait BinCoder {
    /// Codes one bit with `p0` = P(bit = 0) in 1/65536 (1..=65535).
    fn code_raw(&mut self, p0: u32, bit: u32) -> Option<u32>;

    #[inline]
    fn code(&mut self, p: &mut Prob, bit: u32) -> Option<u32> {
        let b = self.code_raw(u32::from(p.p), bit)?;
        p.update(b);
        Some(b)
    }
}

/// Range encoder (32-bit range, carry propagated through a cached byte).
/// Carry-propagating 32-bit range coder ported from Igor Pavlov's LZMA SDK (`RangeCoder`, Public Domain).
struct RcEnc {
    low: u64,
    range: u32,
    cache: u8,
    pending: u64,
    out: Vec<u8>,
}

impl RcEnc {
    fn new() -> Self {
        RcEnc { low: 0, range: u32::MAX, cache: 0, pending: 1, out: Vec::new() }
    }

    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || self.low >> 32 != 0 {
            let carry = (self.low >> 32) as u8;
            let mut c = self.cache;
            while self.pending > 0 {
                self.out.push(c.wrapping_add(carry));
                c = 0xFF;
                self.pending -= 1;
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.pending += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

impl BinCoder for RcEnc {
    #[inline]
    fn code_raw(&mut self, p0: u32, bit: u32) -> Option<u32> {
        let bound = (self.range >> 16) * p0;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += u64::from(bound);
            self.range -= bound;
        }
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.shift_low();
        }
        Some(bit)
    }
}

struct RcDec<'a> {
    d: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RcDec<'a> {
    fn new(d: &'a [u8]) -> Self {
        let mut r = RcDec { d, pos: 0, range: u32::MAX, code: 0 };
        for _ in 0..5 {
            r.code = (r.code << 8) | u32::from(r.next());
        }
        r
    }

    #[inline]
    fn next(&mut self) -> u8 {
        let b = self.d.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }
}

impl BinCoder for RcDec<'_> {
    #[inline]
    fn code_raw(&mut self, p0: u32, _bit: u32) -> Option<u32> {
        let bound = (self.range >> 16) * p0;
        let bit = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(self.next());
        }
        // A valid stream is never read past its end; stop runaway decoding of garbage early.
        if self.pos > self.d.len() + 8 {
            return None;
        }
        Some(bit)
    }
}

const NCLS: usize = 11;

fn bucket8(x: u32) -> usize {
    match x {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=6 => 4,
        7..=10 => 5,
        11..=16 => 6,
        _ => 7,
    }
}

/// Largest magnitude table `t` can code (`None` for the unused tables 4 and 14).
fn table_maxv(t: u8) -> Option<u32> {
    match tab_slot(t)? {
        None => Some(0),
        Some(slot) => {
            let lin = u32::from(LINBITS[usize::from(t)]);
            Some(if lin > 0 { 15 + (1u32 << lin) - 1 } else { HT[slot].dim as u32 - 1 })
        }
    }
}

/// Logistic samples 4096 / (1 + e^-x) for x = -8, -7.5, ..., 8.
const SQUASH_T: [i32; 33] = [
    1, 2, 4, 6, 10, 17, 27, 45, 74, 120, 194, 311, 488, 747, 1102, 1546, 2048, 2550, 2994, 3349, 3608, 3785, 3902, 3976,
    4022, 4051, 4069, 4079, 4086, 4090, 4092, 4094, 4095,
];

/// P(1) in 1/4096 for a logit `d` in 1/256 units (integer interpolation, platform independent).
fn squash(d: i32) -> i32 {
    if d > 2047 {
        return 4095;
    }
    if d < -2047 {
        return 1;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQUASH_T[i] * (128 - w) + SQUASH_T[i + 1] * w + 64) >> 7
}

/// [`squash`] and its inverse as tables. They are filled at the first use rather than stored in
/// the binary, where they would add 16 KiB to every self-extracting stub.
struct Logistic {
    /// Logit of each 12-bit probability.
    stretch: [i16; 4096],
    /// [`squash`] of `index - 2048`.
    squash: [i16; 4096],
}

impl Logistic {
    fn get() -> &'static Logistic {
        static T: OnceLock<Box<Logistic>> = OnceLock::new();
        T.get_or_init(|| {
            let mut stretch = [2047i16; 4096];
            let mut pi = 0usize;
            for x in -2047..=2047 {
                let v = squash(x) as usize;
                for e in stretch.iter_mut().take(v + 1).skip(pi) {
                    *e = x as i16;
                }
                pi = pi.max(v + 1);
            }
            Box::new(Logistic {
                stretch,
                squash: std::array::from_fn(|i| squash(i as i32 - 2048) as i16),
            })
        })
    }

    /// Logit of P(bit = 1).
    #[inline]
    fn stretch(&self, p: &Prob) -> i32 {
        i32::from(self.stretch[usize::from((65535 - p.p) >> 4)])
    }

    /// [`squash`] of any logit, always in 1..=4095.
    #[inline]
    fn squash(&self, d: i64) -> i32 {
        i32::from(self.squash[(d.clamp(-2047, 2047) + 2048) as usize])
    }
}

const NIN: usize = 4;
const MIX_LR: i32 = 24;
const W_LIMIT: i32 = 1 << 20;

/// Weight sets of the logistic mixer (16.16 fixed point).
/// Logistic context mixer following Matt Mahoney (2005), *Adaptive Weighing of Context Models*.
struct Mixer {
    w: Vec<[i32; NIN]>,
}

impl Mixer {
    fn new(sets: usize) -> Self {
        Mixer { w: vec![[22000, 22000, 22000, 0]; sets] }
    }
}

/// Mixes three adaptive probabilities and a bias, codes the bit, updates everything.
#[allow(clippy::too_many_arguments)]
#[inline]
fn code_mixed<C: BinCoder>(
    c: &mut C,
    lg: &Logistic,
    mx: &mut Mixer,
    set: usize,
    pa: &mut Prob,
    pb: &mut Prob,
    pc: &mut Prob,
    bit: u32,
) -> Option<u32> {
    let s = [lg.stretch(pa), lg.stretch(pb), lg.stretch(pc), 256];
    let w = &mut mx.w[set];
    let dot: i64 = (0..NIN).map(|i| i64::from(w[i]) * i64::from(s[i])).sum();
    let p1 = lg.squash(dot >> 16);
    let b = c.code_raw(((4096 - p1) << 4) as u32, bit)?;
    let err = (((b as i32) << 12) - p1) * MIX_LR;
    for i in 0..NIN {
        w[i] = (w[i] + ((s[i] * err + 0x8000) >> 16)).clamp(-W_LIMIT, W_LIMIT);
    }
    pa.update(b);
    pb.update(b);
    pc.update(b);
    Some(b)
}

/// Contexts of the magnitude coder. `prev` keeps the magnitudes of the previous granule of
/// each channel (reset at the start of every run). Three context models are mixed per bit:
/// A (band class, frequency and time neighbours), B (fine band, previous line and same line of
/// the previous granule), C (other channel of the granule, neighbour sums).
struct MagModel {
    za: Vec<Prob>,
    zb: Vec<Prob>,
    zc: Vec<Prob>,
    oa: Vec<Prob>,
    ob: Vec<Prob>,
    oc: Vec<Prob>,
    ua: Vec<Prob>,
    ub: Vec<Prob>,
    uc: Vec<Prob>,
    mx: Mixer,
    esc_len: [Prob; 14],
    esc_bit: [Prob; 14],
    prev: [[u16; 576]; 2],
    prev_gain: [u8; 2],
}

const NA: usize = 4 * NCLS * 64;
const NB: usize = 2 * 22 * 64;
const NC: usize = 2 * 5 * 7 * 64;
const NUA: usize = 13 * 64;
const NUB: usize = 13 * 22 * 16;
const NUC: usize = 13 * 5 * 8;

impl MagModel {
    fn new() -> Self {
        let v = |n: usize| vec![Prob::default(); n];
        MagModel {
            za: v(NA),
            zb: v(NB),
            zc: v(NC),
            oa: v(NA),
            ob: v(NB),
            oc: v(NC),
            ua: v(NUA),
            ub: v(NUB),
            uc: v(NUC),
            mx: Mixer::new(3 * NCLS * 2),
            esc_len: [Prob::default(); 14],
            esc_bit: [Prob::default(); 14],
            prev: [[0; 576]; 2],
            prev_gain: [0; 2],
        }
    }

    fn reset_run(&mut self) {
        self.prev = [[0; 576]; 2];
        self.prev_gain = [0; 2];
    }

    /// Codes the magnitudes of one granule/channel. The encoder passes them in `mags`; the
    /// decoder passes zeros and gets them back. `mags.len()` is the number of coded lines.
    fn code_gr<C: BinCoder>(&mut self, c: &mut C, h: &Hdr, g: &Gc, ch: usize, mags: &mut [u32]) -> Option<()> {
        let lg = Logistic::get();
        let MagModel { za, zb, zc, oa, ob, oc, ua, ub, uc, mx, esc_len, esc_bit, prev, prev_gain } = self;
        let dg = (i32::from(g.gain) - i32::from(prev_gain[ch & 1])).clamp(-3, 3) + 3;
        prev_gain[ch & 1] = g.gain;
        let dg = dg as usize;
        // For the second channel, `prev[0]` already holds this granule's first channel.
        let (p0arr, p1arr) = prev.split_at_mut(1);
        let (prev, cross) = if ch & 1 == 0 { (&mut p0arr[0], None) } else { (&mut p1arr[0], Some(&p0arr[0])) };
        let n = mags.len();
        let bv2 = usize::from(g.big) * 2;
        if n > 576 || bv2 > n {
            return None;
        }
        let (r1, r2) = regions(h, g);
        let tmax = [table_maxv(g.ts[0]), table_maxv(g.ts[1]), table_maxv(g.ts[2])];
        let short = usize::from(g.wsf && g.bt == 2);
        let tab = &SFB_LONG[h.sr];
        let mut band = 0usize;
        for l in 0..n {
            while band < 21 && l >= usize::from(tab[band + 1]) {
                band += 1;
            }
            let (maxv, lin) = if l < bv2 {
                let reg = if l < r1 {
                    0
                } else if l < r2 {
                    1
                } else {
                    2
                };
                (tmax[reg]?, u32::from(LINBITS[usize::from(g.ts[reg])]))
            } else {
                (1, 0)
            };
            let vin = mags[l];
            if maxv == 0 {
                if vin != 0 {
                    return None;
                }
                continue;
            }
            let a1 = if l >= 1 { mags[l - 1] } else { 0 };
            let a2 = if l >= 2 { mags[l - 2] } else { 0 };
            let p0 = u32::from(prev[l]);
            let p1 = if l + 1 < 576 { u32::from(prev[l + 1]) } else { 0 };
            let pm = if l >= 1 { u32::from(prev[l - 1]) } else { 0 };
            let mf = 2 * a1 + a2;
            let mt = 2 * p0 + p1 + pm;
            let f = bucket8(mf);
            let t = bucket8(mt.div_ceil(2));
            let region = usize::from(l >= bv2);
            let cb = match cross {
                None => 0,
                Some(x) => match x[l] {
                    0 => 1,
                    1 => 2,
                    2..=3 => 3,
                    _ => 4,
                },
            };
            let cls = (band / 2).min(NCLS - 1);
            let ia = ((short * 2 + region) * NCLS + cls) * 64 + f * 8 + t;
            let ib = (region * 22 + band) * 64 + (a1.min(7) as usize) * 8 + p0.min(7) as usize;
            let ic = (((short * 5 + cb) * 7 + dg) * 8 + f) * 8 + bucket8(mt);
            let set = (cls * 2 + region) * 3;
            let mut v = 0u32;
            if code_mixed(c, lg, mx, set, &mut za[ia], &mut zb[ib], &mut zc[ic], u32::from(vin > 0))? == 1 {
                v = 1;
                if maxv > 1 && code_mixed(c, lg, mx, set + 1, &mut oa[ia], &mut ob[ib], &mut oc[ic], u32::from(vin > 1))? == 1
                {
                    v = 2;
                    let lim = maxv.min(15);
                    let sum = bucket8((mf + mt).div_ceil(2));
                    let am = a1.max(p0).min(15) as usize;
                    while v < lim {
                        let k = v as usize - 2;
                        let b = code_mixed(
                            c,
                            lg,
                            mx,
                            set + 2,
                            &mut ua[k * 64 + f * 8 + t],
                            &mut ub[(k * 22 + band) * 16 + am],
                            &mut uc[(k * 5 + cb) * 8 + sum],
                            u32::from(vin > v),
                        )?;
                        if b == 0 {
                            break;
                        }
                        v += 1;
                    }
                    if v == 15 && maxv > 15 {
                        let ein = vin.saturating_sub(15);
                        let nin = 32 - ein.leading_zeros();
                        let mut nbits = 0u32;
                        while nbits < lin {
                            if c.code(&mut esc_len[(nbits as usize).min(13)], u32::from(nin > nbits))? == 0 {
                                break;
                            }
                            nbits += 1;
                        }
                        let mut e = 0u32;
                        if nbits > 0 {
                            e = 1;
                            for i in (0..nbits - 1).rev() {
                                let b = c.code(&mut esc_bit[(i as usize).min(13)], (ein >> i) & 1)?;
                                e = (e << 1) | b;
                            }
                        }
                        v = 15 + e;
                    }
                }
            }
            mags[l] = v;
        }
        for l in 0..576 {
            prev[l] = if l < n { mags[l].min(65535) as u16 } else { 0 };
        }
        Some(())
    }
}

/// Encoder side of [`Layout::Coded`]: the model and range coder live for the whole input.
struct CodedEnc {
    model: MagModel,
    rc: RcEnc,
}

fn put_mag(out: &mut Vec<u8>, v: u32) {
    if v < 255 {
        out.push(v as u8);
    } else {
        out.push(255);
        put_varint(out, u64::from(v - 255));
    }
}

fn get_mag(c: &mut Cur) -> Option<u32> {
    let b = c.u8()?;
    if b < 255 {
        return Some(u32::from(b));
    }
    let v = c.varint()?.checked_add(255)?;
    (v <= u64::from(MAX_MAG)).then_some(v as u32)
}

// ---------------------------------------------------------------------------------------------
// Side-information records
// ---------------------------------------------------------------------------------------------

fn put_si_parsed(out: &mut Vec<u8>, h: &Hdr, s: &Side, gap_bytes: usize) {
    out.push(1);
    put_varint(out, gap_bytes as u64);
    out.push(s.private);
    if !h.lsf {
        out.push((s.scfsi[0] << 4) | s.scfsi[1]);
    }
    for gr in 0..h.ngr {
        for ch in 0..h.nch {
            let g = &s.g[gr][ch];
            out.push((g.big >> 8) as u8);
            out.push(g.big as u8);
            out.push(g.gain);
            if h.lsf {
                out.push((g.sfc >> 8) as u8);
            }
            out.push(g.sfc as u8);
            out.push(
                u8::from(g.wsf)
                    | (g.bt << 1)
                    | (u8::from(g.mixed) << 3)
                    | (u8::from(g.pre) << 4)
                    | (u8::from(g.scale) << 5)
                    | (u8::from(g.c1t) << 6),
            );
            out.push(g.ts[0]);
            out.push(g.ts[1]);
            if g.wsf {
                out.extend_from_slice(&g.sbg);
            } else {
                out.push(g.ts[2]);
                out.push(g.r0);
                out.push(g.r1);
            }
        }
    }
}

/// Reads a parsed-frame record (after its kind byte). `p23` and `mdb` stay 0.
fn get_si_parsed(c: &mut Cur, h: &Hdr) -> Option<(Side, usize)> {
    let gap = c.usize()?;
    let mut s = Side { private: c.u8()?, ..Side::default() };
    if u32::from(s.private) >> private_bits(h) != 0 {
        return None;
    }
    if !h.lsf {
        let b = c.u8()?;
        s.scfsi = [b >> 4, b & 15];
        if h.nch == 1 && s.scfsi[1] != 0 {
            return None;
        }
    }
    for gr in 0..h.ngr {
        for ch in 0..h.nch {
            let g = &mut s.g[gr][ch];
            g.big = (u16::from(c.u8()?) << 8) | u16::from(c.u8()?);
            if g.big > 288 {
                return None;
            }
            g.gain = c.u8()?;
            g.sfc = if h.lsf { u16::from(c.u8()?) << 8 } else { 0 };
            g.sfc |= u16::from(c.u8()?);
            if g.sfc >> (if h.lsf { 9 } else { 4 }) != 0 {
                return None;
            }
            let f = c.u8()?;
            if f & 0x80 != 0 {
                return None;
            }
            g.wsf = f & 1 != 0;
            g.bt = (f >> 1) & 3;
            g.mixed = f & 8 != 0;
            g.pre = f & 16 != 0;
            g.scale = f & 32 != 0;
            g.c1t = f & 64 != 0;
            if (!g.wsf && (g.bt != 0 || g.mixed)) || (h.lsf && g.pre) {
                return None;
            }
            g.ts[0] = c.u8()?;
            g.ts[1] = c.u8()?;
            if g.wsf {
                for k in 0..3 {
                    g.sbg[k] = c.u8()?;
                    if g.sbg[k] > 7 {
                        return None;
                    }
                }
            } else {
                g.ts[2] = c.u8()?;
                g.r0 = c.u8()?;
                g.r1 = c.u8()?;
                if g.r0 > 15 || g.r1 > 7 {
                    return None;
                }
            }
            if g.ts.iter().any(|&t| t > 31) {
                return None;
            }
        }
    }
    Some((s, gap))
}

// ---------------------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------------------

/// Counters reported by [`encode_stats`].
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub runs: usize,
    pub frames: usize,
    pub parsed_frames: usize,
    pub raw_frames: usize,
    pub literal_bytes: usize,
    pub frame_bytes: usize,
    /// Main-data bits of the parsed frames.
    pub parsed_main_bits: u64,
    /// Reservoir bits kept verbatim in the gap stream.
    pub gap_bits: u64,
    pub stream_bytes: [usize; NS],
}

struct PFrame {
    side: Side,
    gap_bytes: usize,
    gap_start: usize,
    gap_end: usize,
    grs: [[Gr; 2]; 2],
}

/// Tries to unpack frame data starting at byte `s` of `r`; on success the lines are appended to
/// `q`, and the frame re-encodes bit for bit.
fn parse_frame(rbuf: &[u8], s: usize, h: &Hdr, side: &Side, q: &mut Vec<i32>) -> Option<[[Gr; 2]; 2]> {
    let q0 = q.len();
    let res = (|| {
        let mut grs = [[Gr::default(); 2]; 2];
        let mut pos = s * 8;
        for gr in 0..h.ngr {
            for ch in 0..h.nch {
                let len = usize::from(side.g[gr][ch].p23);
                let mut r = BitReader::new(rbuf, pos, pos + len);
                if r.left() != len {
                    return None;
                }
                let mut d = read_gr(&mut r, h, side, gr, ch, q)?;
                d.off -= q0;
                grs[gr][ch] = d;
                pos += len;
            }
        }
        // Verify: re-encode and compare bit for bit.
        let mut w = BitWriter::new();
        for gr in 0..h.ngr {
            for ch in 0..h.nch {
                let d = &grs[gr][ch];
                let start = w.bit_len();
                write_gr(&mut w, h, side, gr, ch, d, &q[q0 + d.off..])?;
                if w.bit_len() - start != usize::from(side.g[gr][ch].p23) {
                    return None;
                }
            }
        }
        let nbits = w.bit_len();
        bits_equal(rbuf, s * 8, &w.finish(), nbits).then_some(grs)
    })();
    if res.is_none() {
        q.truncate(q0);
    }
    res
}

fn push_gap(gap: &mut Vec<u8>, rbuf: &[u8], a: usize, b: usize) {
    if b > a {
        let mut w = BitWriter::new();
        // In range by construction (a <= b <= 8 * rbuf.len()).
        let _ = w.copy_bits(rbuf, a, b - a);
        gap.extend_from_slice(&w.finish());
    }
}

fn encode_run(
    p: &[u8],
    frames: &[(usize, Hdr)],
    layout: Layout,
    block: usize,
    st: &mut [Vec<u8>; NS],
    stats: &mut Stats,
    mut coded: Option<&mut CodedEnc>,
) -> Option<()> {
    if let Some(ce) = coded.as_deref_mut() {
        ce.model.reset_run();
    }
    let mut rbuf = Vec::new();
    let mut area_off = Vec::with_capacity(frames.len());
    for &(off, h) in frames {
        area_off.push(rbuf.len());
        rbuf.extend_from_slice(&p[off + h.head_len()..off + h.len]);
        stats.frame_bytes += h.len;
    }
    let rbits = rbuf.len() * 8;
    let mut prev_end = 0usize;
    for (b0, chunk) in frames.chunks(block).enumerate() {
        let base = b0 * block;
        let mut q: Vec<i32> = Vec::new();
        let mut recs: Vec<Option<PFrame>> = Vec::with_capacity(chunk.len());
        for (k, &(off, h)) in chunk.iter().enumerate() {
            let i = base + k;
            let crc = if h.crc { 2 } else { 0 };
            let side_bytes = &p[off + 4 + crc..off + 4 + crc + h.side];
            let side = read_side(&h, side_bytes);
            let mut rec = None;
            if let Some(side) = side {
                let total: usize = (0..h.ngr).flat_map(|gr| (0..h.nch).map(move |ch| (gr, ch))).map(|(gr, ch)| usize::from(side.g[gr][ch].p23)).sum();
                let mdb = usize::from(side.mdb);
                if mdb <= area_off[i] {
                    let s = area_off[i] - mdb;
                    // Main data must end inside the frame's own area (as the standard requires).
                    let own_end = (area_off[i] + h.len - h.head_len()) * 8;
                    if s * 8 >= prev_end && s * 8 + total <= own_end.min(rbits) {
                        let qbase = q.len();
                        if let Some(mut grs) = parse_frame(&rbuf, s, &h, &side, &mut q) {
                            for gr in grs.iter_mut() {
                                for d in gr.iter_mut() {
                                    d.off += qbase;
                                }
                            }
                            let gap_bytes = s - prev_end.div_ceil(8);
                            rec = Some(PFrame { side, gap_bytes, gap_start: prev_end, gap_end: s * 8, grs });
                            prev_end = s * 8 + total;
                            stats.parsed_main_bits += total as u64;
                        }
                    }
                }
            }
            // Header (+ CRC) and side information.
            st[S_HDR].extend_from_slice(&p[off..off + 4 + crc]);
            match &rec {
                Some(pf) => {
                    put_si_parsed(&mut st[S_SI], &h, &pf.side, pf.gap_bytes);
                    stats.parsed_frames += 1;
                }
                None => {
                    st[S_SI].push(0);
                    st[S_SI].extend_from_slice(side_bytes);
                    stats.raw_frames += 1;
                }
            }
            recs.push(rec);
        }
        // Gaps, scalefactors and count1 sizes in frame order; collect the layout entries.
        let mut ents: Vec<(usize, usize)> = Vec::new();
        let mut offs: Vec<usize> = Vec::new();
        let mut meta: Vec<(usize, usize, usize)> = Vec::new();
        for (k, rec) in recs.iter().enumerate() {
            let Some(pf) = rec else { continue };
            let h = &chunk[k].1;
            stats.gap_bits += (pf.gap_end - pf.gap_start) as u64;
            push_gap(&mut st[S_GAP], &rbuf, pf.gap_start, pf.gap_end);
            for gr in 0..h.ngr {
                for ch in 0..h.nch {
                    let d = &pf.grs[gr][ch];
                    st[S_SCF].extend_from_slice(&d.scf[..usize::from(d.nscf)]);
                    st[S_C1].push(d.c1);
                    ents.push((usize::from(d.n), h.sr));
                    offs.push(d.off);
                    meta.push((k, gr, ch));
                }
            }
        }
        if let Some(ce) = coded.as_deref_mut() {
            let mut mags = Vec::with_capacity(576);
            for (e, &(n, _)) in ents.iter().enumerate() {
                let (k, gr, ch) = meta[e];
                let pf = recs[k].as_ref()?;
                mags.clear();
                mags.extend(q[offs[e]..offs[e] + n].iter().map(|v| v.unsigned_abs()));
                let want = mags.clone();
                ce.model.code_gr(&mut ce.rc, &chunk[k].1, &pf.side.g[gr][ch], ch, &mut mags)?;
                if mags != want {
                    return None;
                }
            }
        } else {
            let mag = &mut st[S_MAG];
            for_each_line(layout, &ents, |e, l| {
                put_mag(mag, q[offs[e] + l].unsigned_abs());
                Some(())
            })?;
        }
        let mut sg = BitWriter::new();
        for (e, &(n, _)) in ents.iter().enumerate() {
            for &v in &q[offs[e]..offs[e] + n] {
                if v != 0 {
                    sg.put(u32::from(v < 0), 1);
                }
            }
        }
        st[S_SGN].extend_from_slice(&sg.finish());
    }
    stats.gap_bits += (rbits - prev_end) as u64;
    push_gap(&mut st[S_GAP], &rbuf, prev_end, rbits);
    Some(())
}

/// Repacks an MP3 stream with the default layout. Returns `false` (and leaves `out` empty) when
/// fewer than [`MIN_PARSED_FRAMES`] frames could be unpacked.
pub fn encode(p: &[u8], out: &mut Vec<u8>) -> bool {
    encode_with(p, out, DEFAULT_LAYOUT, DEFAULT_BLOCK_LOG2)
}

/// [`encode`] with an explicit layout and block size.
pub fn encode_with(p: &[u8], out: &mut Vec<u8>, layout: Layout, block_log2: u8) -> bool {
    match encode_stats(p, out, layout, block_log2) {
        Some(st) if st.parsed_frames >= MIN_PARSED_FRAMES => true,
        _ => {
            out.clear();
            false
        }
    }
}

/// Repacks `p` and returns the counters. The output is always produced when `Some` is returned,
/// even with no parsed frame (the caller decides whether it is worth using).
pub fn encode_stats(p: &[u8], out: &mut Vec<u8>, layout: Layout, block_log2: u8) -> Option<Stats> {
    out.clear();
    if block_log2 > if layout == Layout::Coded { MAX_BLOCK_LOG2_CODED } else { MAX_BLOCK_LOG2 } {
        return None;
    }
    let block = 1usize << block_log2;
    let mut coded = (layout == Layout::Coded).then(|| CodedEnc { model: MagModel::new(), rc: RcEnc::new() });
    let items = scan(p);
    let mut st: [Vec<u8>; NS] = Default::default();
    let mut stats = Stats::default();
    let mut item_hdr = Vec::new();
    put_varint(&mut item_hdr, items.len() as u64);
    for it in &items {
        match it {
            Item::Lit(a, b) => {
                put_varint(&mut item_hdr, ((b - a) as u64) << 1);
                st[S_LIT].extend_from_slice(&p[*a..*b]);
                stats.literal_bytes += b - a;
            }
            Item::Run(frames) => {
                put_varint(&mut item_hdr, ((frames.len() as u64) << 1) | 1);
                stats.runs += 1;
                stats.frames += frames.len();
                encode_run(p, frames, layout, block, &mut st, &mut stats, coded.as_mut())?;
            }
        }
    }
    if let Some(ce) = coded {
        st[S_MAG] = ce.rc.finish();
    }
    out.push(FORMAT);
    out.push(layout as u8);
    out.push(block_log2);
    put_varint(out, p.len() as u64);
    out.extend_from_slice(&item_hdr);
    for (k, s) in st.iter().enumerate() {
        put_varint(out, s.len() as u64);
        stats.stream_bytes[k] = s.len();
    }
    for s in &st {
        out.extend_from_slice(s);
    }
    Some(stats)
}

// ---------------------------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------------------------

struct DFrame {
    head: [u8; 6],
    head_len: usize,
    h: Hdr,
    raw_side: Option<std::ops::Range<usize>>,
    side: Side,
    parsed: bool,
    gap_bytes: usize,
    area_off: usize,
    area_len: usize,
    grs: [[Gr; 2]; 2],
}

/// Decoder side of [`Layout::Coded`].
struct CodedDec<'a> {
    model: MagModel,
    rc: RcDec<'a>,
}

#[allow(clippy::too_many_arguments)]
fn decode_run(
    nf: usize,
    layout: Layout,
    block: usize,
    s: &mut [Cur; NS],
    si_base: &[u8],
    out: &mut Vec<u8>,
    limit: usize,
    mut coded: Option<&mut CodedDec>,
) -> Option<()> {
    // Every frame needs at least 4 header bytes: bound the frame count before allocating.
    if nf > s[S_HDR].remaining() / 4 {
        return None;
    }
    if let Some(cd) = coded.as_deref_mut() {
        cd.model.reset_run();
    }
    // A `DFrame` is far larger than the bytes of its frame: grow the table with the frames read.
    let mut frames: Vec<DFrame> = Vec::with_capacity(nf.min(4096));
    let mut rw = BitWriter::new();
    let mut area_total = 0usize;
    let mut run_len = 0usize;
    let mut done = 0usize;
    while done < nf {
        let cnt = block.min(nf - done);
        let first = frames.len();
        // Phase 1: headers, side information, scalefactors and count1 sizes.
        let mut ents: Vec<(usize, usize)> = Vec::new();
        let mut ent_ref: Vec<(usize, usize, usize)> = Vec::new();
        for _ in 0..cnt {
            let mut head = [0u8; 6];
            head[..4].copy_from_slice(s[S_HDR].take(4)?);
            let h = parse_hdr(&head)?;
            let head_len = if h.crc {
                head[4..6].copy_from_slice(s[S_HDR].take(2)?);
                6
            } else {
                4
            };
            let kind = s[S_SI].u8()?;
            let area_len = h.len - h.head_len();
            let mut f = DFrame {
                head,
                head_len,
                h,
                raw_side: None,
                side: Side::default(),
                parsed: false,
                gap_bytes: 0,
                area_off: area_total,
                area_len,
                grs: [[Gr::default(); 2]; 2],
            };
            area_total = area_total.checked_add(area_len)?;
            // The rebuilt frames may not exceed the declared output size.
            run_len = run_len.checked_add(h.len)?;
            if run_len > limit {
                return None;
            }
            match kind {
                0 => {
                    let start = s[S_SI].pos;
                    s[S_SI].take(h.side)?;
                    // Raw side bytes are copied verbatim; they need not parse.
                    f.raw_side = Some(start..start + h.side);
                }
                1 => {
                    let (side, gap) = get_si_parsed(&mut s[S_SI], &h)?;
                    f.side = side;
                    f.gap_bytes = gap;
                    f.parsed = true;
                    for gr in 0..h.ngr {
                        for ch in 0..h.nch {
                            let mut widths = [0u8; 40];
                            let nw = scf_widths(&h, &f.side, gr, ch, &mut widths);
                            let d = &mut f.grs[gr][ch];
                            d.nscf = nw as u8;
                            let raw = s[S_SCF].take(nw)?;
                            for k in 0..nw {
                                if raw[k] >> widths[k] != 0 {
                                    return None;
                                }
                                d.scf[k] = raw[k];
                            }
                            d.c1 = s[S_C1].u8()?;
                            let n = usize::from(f.side.g[gr][ch].big) * 2 + 4 * usize::from(d.c1);
                            if n > 576 {
                                return None;
                            }
                            d.n = n as u16;
                            ent_ref.push((frames.len(), gr, ch));
                            ents.push((n, h.sr));
                        }
                    }
                }
                _ => return None,
            }
            frames.push(f);
        }
        // Phase 2: magnitudes in layout order. In the byte layouts each line costs at least one
        // byte of `MAG`; the coded layout is bounded by the block size (at most 64 frames).
        let total_lines: usize = ents.iter().map(|e| e.0).sum();
        if coded.is_none() && total_lines > s[S_MAG].remaining() {
            return None;
        }
        let mut offs = Vec::with_capacity(ents.len());
        let mut acc = 0usize;
        for e in &ents {
            offs.push(acc);
            acc += e.0;
        }
        let mut q = vec![0i32; total_lines];
        if let Some(cd) = coded.as_deref_mut() {
            let mut mags = Vec::with_capacity(576);
            for (k, &(fi, gr, ch)) in ent_ref.iter().enumerate() {
                let f = &frames[fi];
                mags.clear();
                mags.resize(ents[k].0, 0u32);
                cd.model.code_gr(&mut cd.rc, &f.h, &f.side.g[gr][ch], ch, &mut mags)?;
                for (dst, &m) in q[offs[k]..offs[k] + ents[k].0].iter_mut().zip(&mags) {
                    *dst = m as i32;
                }
            }
        } else {
            let mag = &mut s[S_MAG];
            for_each_line(layout, &ents, |e, l| {
                q[offs[e] + l] = get_mag(mag)? as i32;
                Some(())
            })?;
        }
        // Phase 3: signs, frame-major.
        let nz = q.iter().filter(|&&v| v != 0).count();
        let sbytes = s[S_SGN].take(nz.div_ceil(8))?;
        let mut sr = BitReader::new(sbytes, 0, nz);
        for v in q.iter_mut() {
            if *v != 0 && sr.bits(1)? == 1 {
                *v = -*v;
            }
        }
        for (k, &(fi, gr, ch)) in ent_ref.iter().enumerate() {
            frames[fi].grs[gr][ch].off = offs[k];
        }
        // Phase 4: rebuild the reservoir bits of the block's parsed frames.
        for f in frames[first..].iter_mut() {
            if !f.parsed {
                continue;
            }
            let prev_end = rw.bit_len();
            let start = prev_end.div_ceil(8).checked_add(f.gap_bytes)?;
            if start > f.area_off {
                return None;
            }
            let mdb = f.area_off - start;
            if mdb > if f.h.lsf { 255 } else { 511 } {
                return None;
            }
            f.side.mdb = mdb as u16;
            let gap_bits = start * 8 - prev_end;
            if gap_bits > 0 {
                let g = s[S_GAP].take(gap_bits.div_ceil(8))?;
                rw.copy_bits(g, 0, gap_bits)?;
            }
            let own_end = (f.area_off + f.area_len) * 8;
            for gr in 0..f.h.ngr {
                for ch in 0..f.h.nch {
                    let b = rw.bit_len();
                    let d = f.grs[gr][ch];
                    write_gr(&mut rw, &f.h, &f.side, gr, ch, &d, &q[d.off..d.off + usize::from(d.n)])?;
                    let len = rw.bit_len() - b;
                    if len > 4095 {
                        return None;
                    }
                    f.side.g[gr][ch].p23 = len as u16;
                }
            }
            // Main data ends inside the frame's own area (the encoder only unpacks such frames).
            if rw.bit_len() > own_end {
                return None;
            }
        }
        done += cnt;
    }
    let rbits = area_total * 8;
    let prev_end = rw.bit_len();
    if prev_end > rbits {
        return None;
    }
    if rbits > prev_end {
        let g = s[S_GAP].take((rbits - prev_end).div_ceil(8))?;
        rw.copy_bits(g, 0, rbits - prev_end)?;
    }
    let rbuf = rw.finish();
    // Emit the frames.
    for f in &frames {
        out.extend_from_slice(&f.head[..f.head_len]);
        match &f.raw_side {
            Some(rg) => out.extend_from_slice(&si_base[rg.clone()]),
            None => {
                let mut w = BitWriter::new();
                write_side(&f.h, &f.side, &mut w);
                let b = w.finish();
                if b.len() != f.h.side {
                    return None;
                }
                out.extend_from_slice(&b);
            }
        }
        out.extend_from_slice(&rbuf[f.area_off..f.area_off + f.area_len]);
    }
    Some(())
}

/// Reads the lengths of the streams, which must fill the rest of the input.
fn stream_lens(c: &mut Cur) -> Option<[usize; NS]> {
    let mut lens = [0usize; NS];
    for l in lens.iter_mut() {
        *l = c.usize()?;
    }
    let mut sum = 0usize;
    for &l in &lens {
        sum = sum.checked_add(l)?;
    }
    (sum == c.remaining()).then_some(lens)
}

/// Where `MAG` lies in the repacked stream `p` when this transform entropy-coded it
/// ([`Layout::Coded`]). `None` for the byte layouts, and when `p` is not such a stream. It reads
/// the headers only, so the streams may still turn out to be damaged.
pub fn coded_mag(p: &[u8]) -> Option<std::ops::Range<usize>> {
    let mut c = Cur::new(p);
    if c.u8()? != FORMAT || Layout::from_u8(c.u8()?)? != Layout::Coded {
        return None;
    }
    c.take(1)?; // block size
    c.varint()?; // length of the MP3 file
    for _ in 0..c.usize()? {
        c.varint()?;
    }
    let lens = stream_lens(&mut c)?;
    let start = c.pos + lens[..S_MAG].iter().sum::<usize>();
    Some(start..start + lens[S_MAG])
}

fn decode_inner(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> Option<()> {
    let mut c = Cur::new(p);
    if c.u8()? != FORMAT {
        return None;
    }
    let layout = Layout::from_u8(c.u8()?)?;
    let block_log2 = c.u8()?;
    if block_log2 > if layout == Layout::Coded { MAX_BLOCK_LOG2_CODED } else { MAX_BLOCK_LOG2 } {
        return None;
    }
    let total = c.usize()?;
    if total > max_out {
        return None;
    }
    let nitems = c.usize()?;
    if nitems > c.remaining() {
        return None;
    }
    let mut items = Vec::with_capacity(nitems);
    for _ in 0..nitems {
        let v = c.varint()?;
        items.push((v & 1 == 1, usize::try_from(v >> 1).ok()?));
    }
    let lens = stream_lens(&mut c)?;
    let mut pos = c.pos;
    let mut streams: Vec<&[u8]> = Vec::with_capacity(NS);
    for &l in &lens {
        streams.push(&p[pos..pos + l]);
        pos += l;
    }
    let si_base = streams[S_SI];
    let mut s: [Cur; NS] = std::array::from_fn(|k| Cur::new(streams[k]));
    let mut coded = (layout == Layout::Coded).then(|| CodedDec { model: MagModel::new(), rc: RcDec::new(streams[S_MAG]) });
    if coded.is_some() {
        // The coded magnitude stream is read through the range decoder.
        s[S_MAG] = Cur::new(&[]);
    }
    // Bounded reservation: the declared size is only a hint.
    out.reserve(total.min(p.len().saturating_mul(8)).min(1 << 30));
    for (is_run, n) in items {
        if is_run {
            if n == 0 {
                return None;
            }
            let limit = total - out.len();
            decode_run(n, layout, 1usize << block_log2, &mut s, si_base, out, limit, coded.as_mut())?;
        } else {
            out.extend_from_slice(s[S_LIT].take(n)?);
        }
        if out.len() > total {
            return None;
        }
    }
    if s.iter().any(|c| c.remaining() != 0) || out.len() != total {
        return None;
    }
    if let Some(cd) = &coded
        && cd.rc.pos > streams[S_MAG].len()
    {
        return None;
    }
    Some(())
}

/// Restores the original MP3 bytes. Returns `false` on malformed input (`out` is then cleared).
pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that announces more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    out.clear();
    if decode_inner(p, out, max_out).is_some() {
        true
    } else {
        out.clear();
        false
    }
}

/// True when `p` decodes exactly to `want`.
pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    let mut out = Vec::with_capacity(want.len());
    decode_bounded(p, &mut out, want.len()) && out == want
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Prob::update` before the reciprocal table: a signed division, truncated toward zero.
    fn update_by_division(s: Prob, bit: u32) -> Prob {
        let p = i32::from(s.p);
        let t = if bit == 0 { 65535 } else { 0 };
        let np = p + (t - p) / (i32::from(s.n) + 2);
        Prob { p: np.clamp(64, 65472) as u16, n: if s.n < PROB_LIMIT { s.n + 1 } else { s.n } }
    }

    #[test]
    fn prob_update_equals_the_division_for_every_state() {
        for n in 0..=PROB_LIMIT {
            for p in 0..=u16::MAX {
                for bit in 0..=1 {
                    let old = Prob { p, n };
                    let mut new = old;
                    new.update(bit);
                    let want = update_by_division(old, bit);
                    assert_eq!((new.p, new.n), (want.p, want.n), "p {p} n {n} bit {bit}");
                }
            }
        }
    }

    #[test]
    fn squash_table_equals_the_interpolation() {
        let lg = Logistic::get();
        for d in -2050..=2050 {
            // What `code_mixed` computed before the table.
            let want = squash(d.clamp(-2047, 2047)).clamp(1, 4095);
            assert_eq!(lg.squash(i64::from(d)), want, "d {d}");
            assert_eq!(squash(d), want, "saturation at d {d}");
        }
        // The mixer can go far past the table.
        for d in [i64::MIN, -(1 << 33), 1 << 33, i64::MAX] {
            assert_eq!(lg.squash(d), if d < 0 { 1 } else { 4095 }, "d {d}");
        }
    }

    #[test]
    fn stretch_table_is_the_first_logit_that_reaches_the_probability() {
        let lg = Logistic::get();
        for p in 0..=u16::MAX {
            let v = i32::from((65535 - p) >> 4);
            let want = (-2047..=2047).find(|&x| squash(x) >= v).unwrap_or(2047);
            assert_eq!(lg.stretch(&Prob { p, n: 0 }), want, "p {p}");
        }
    }
}
