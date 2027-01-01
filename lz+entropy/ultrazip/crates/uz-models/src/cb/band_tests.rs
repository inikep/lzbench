//! Entropy bands after the BWT in bounded Balanced segments (`CbCodec`, levels 8 and 9).
//!
//! One BWT, then `K` contiguous bands of its output coded with independent ultra CM states,
//! flagged by bit 0x40 of the block flags. The blocks under test are built here from the
//! codec's stages, so the wire layout checked does not depend on the encoder's choices.

use super::*;
use crate::traits::Block;

const L9_FLAGS: u8 = 4 << 3;
const LZP: u8 = 4;
const BANDS: u8 = 0x40;
const MIB: usize = 1 << 20;

/// xorshift bytes drawn from the `symbols` lowest letters (0 for all 256 values).
fn noise(len: usize, mut seed: u64, symbols: u32) -> Vec<u8> {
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

/// Text-like input: words from a small vocabulary, so ultra CM codes it well.
fn words(len: usize, seed: u64) -> Vec<u8> {
    const VOCAB: [&[u8]; 12] = [
        b"the ", b"of ", b"band ", b"entropy ", b"model ", b"segment ", b"order ", b"context ",
        b"sorted ", b"block ", b"and ", b"wheeler ",
    ];
    let pick = noise(len / 2 + 16, seed, 0);
    let mut v = Vec::with_capacity(len + 16);
    let mut i = 0;
    while v.len() < len {
        v.extend_from_slice(VOCAB[pick[i] as usize % VOCAB.len()]);
        i += 1;
    }
    v.truncate(len);
    v
}

/// Every `period`-th 4 KiB chunk repeats the one before it: LZP removes about 1/period.
fn repeats(len: usize, period: usize) -> Vec<u8> {
    let mut v = words(len, 0x51);
    for i in (period..len / 4096).step_by(period) {
        v.copy_within((i - 1) * 4096..i * 4096, i * 4096);
    }
    v
}

/// A bounded L9 block of `data` (through LZP when `lzp` is given) whose BWT output is cut at
/// `bounds` (band end offsets, the last one `bwt_n`), each band coded with its own ultra CM.
fn band_block(data: &[u8], lzp: Option<(i32, u8)>, bounds: &[usize]) -> Vec<u8> {
    let mut blk = vec![0u8; 9];
    let (src, esc) = match lzp {
        Some((hb, ml)) => {
            let (buf, esc) = lzp_encode(data, hb, ml).expect("LZP applies");
            (buf, Some((esc, hb, ml)))
        }
        None => (data.to_vec(), None),
    };
    let (l, bres) = bwt_forward(&src);
    assert_eq!(*bounds.last().unwrap(), l.len());
    if let Some((esc, hb, ml)) = esc {
        put_u32(&mut blk, l.len() as u32);
        blk.extend_from_slice(&[esc, hb as u8, ml]);
    }
    put_u32(&mut blk, bres.primary);
    blk.push(bres.num_stripes);
    blk.push(bounds.len() as u8);
    let mut streams = Vec::new();
    let mut lo = 0;
    for &hi in bounds {
        let mut s = Vec::new();
        bwt_cm_ultra_encode(&l[lo..hi], &mut s);
        put_u32(&mut blk, (hi - lo) as u32);
        put_u32(&mut blk, s.len() as u32);
        streams.push(s);
        lo = hi;
    }
    for s in streams {
        blk.extend_from_slice(&s);
    }
    let payload = (blk.len() - 9) as u32;
    blk[0..4].copy_from_slice(&payload.to_le_bytes());
    blk[4..8].copy_from_slice(&(data.len() as u32).to_le_bytes());
    blk[8] = L9_FLAGS | BANDS | if lzp.is_some() { LZP } else { 0 };
    blk
}

/// The encoder's cut: `k` bands of `n` bytes ending at `(i + 1) * n / k`.
fn even(n: usize, k: usize) -> Vec<usize> {
    (1..=k).map(|i| i * n / k).collect()
}

/// Offset of the band table in a block without LZP: block header (9) and BWT header (5).
const TABLE: usize = 9 + 5;

fn decode(blk: &[u8], len: usize, level: i32) -> Result<Vec<u8>> {
    <CbCodec as Block>::decode(blk, len, level)
}

fn decode_mt(blk: &[u8], len: usize, level: i32, threads: usize) -> Result<Vec<u8>> {
    use uz_kernels::{MemoryPlan, StreamKind, Tier};
    let plan = MemoryPlan::compute(900 << 20, len, StreamKind::Generic, Tier::Balanced);
    <CbCodec as Block>::decode_mt(blk, len, level, &plan, &spare_beside_caller(threads))
}

fn segment(data: &[u8], level: i32, threads: usize) -> Vec<u8> {
    use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};
    let plan = MemoryPlan::compute(900 << 20, data.len(), StreamKind::Generic, Tier::Balanced);
    let desc = StreamDescriptor::generic(StreamKind::Generic);
    crate::encode_for_tier(data, &desc, &plan, level, threads).unwrap()
}

fn unsegment(seg: &[u8], len: usize, level: i32, threads: usize) -> Result<Vec<u8>> {
    use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};
    let plan = MemoryPlan::compute(900 << 20, len, StreamKind::Generic, Tier::Balanced);
    let desc = StreamDescriptor::generic(StreamKind::Generic);
    crate::decode_for_tier(seg, &desc, &plan, level, threads)
}

#[test]
fn l9_segments_of_two_mib_and_more_code_bands() {
    let n = 2 * MIB + MIB / 2;
    let data = words(n, 7);
    for level in [8, 9] {
        let blk = <CbCodec as Block>::encode(&data, level);
        assert_eq!(blk[8], L9_FLAGS | BANDS, "level {level}");
        assert_eq!(blk, band_block(&data, None, &even(n, 2)), "level {level}");
        assert_eq!(decode(&blk, n, level).unwrap(), data, "level {level}");
    }
}

/// Levels without entropy bands: only the forward BWT can take the helpers.
#[test]
fn forward_bwt_helpers_do_not_change_the_block() {
    let data = words(BWT_FORWARD_MT_MIN, 11);
    for level in [1, 5] {
        let alone = encode_segment_block(&data, level, &SpareThreads::new(0));
        let spare = SpareThreads::new(8);
        assert!(encode_segment_block(&data, level, &spare) == alone, "level {level}");
        assert_eq!(spare.helpers_started(), BWT_FORWARD_HELPERS, "level {level}");
        let short = SpareThreads::new(8);
        encode_segment_block(&data[1..], level, &short);
        assert_eq!(short.helpers_started(), 0, "level {level}: too short for helpers");
    }
}

#[test]
fn band_count_follows_the_bwt_length_only() {
    // Below two bands' worth the legacy block is kept, byte for byte.
    let short = words(2 * MIB - 1, 9);
    let blk = <CbCodec as Block>::encode(&short, 9);
    assert_eq!(blk[8], L9_FLAGS);
    assert_eq!(blk, compress_block_impl(&short, 9, None, false, None));
    // Release only: ultra CM on several MiB takes minutes unoptimized.
    if cfg!(debug_assertions) {
        return;
    }
    for (n, k) in [(3 * MIB, 3), (4 * MIB, 4), (6 * MIB + 5, 4)] {
        let data = words(n, n as u64);
        let blk = <CbCodec as Block>::encode(&data, 9);
        assert_eq!(blk[8], L9_FLAGS | BANDS, "{n} bytes");
        assert_eq!(usize::from(blk[TABLE]), k, "{n} bytes");
        assert_eq!(blk, band_block(&data, None, &even(n, k)), "{n} bytes");
    }
}

#[test]
fn levels_below_8_never_code_bands() {
    let data = words(2 * MIB + 1, 11);
    for level in [5, 7] {
        let blk = <CbCodec as Block>::encode(&data, level);
        assert_eq!(blk[8] & BANDS, 0, "level {level}");
        assert_eq!(decode(&blk, data.len(), level).unwrap(), data, "level {level}");
    }
}

#[test]
fn archives_are_identical_at_every_thread_count() {
    let data = words(2 * MIB + 4096, 13);
    let one = segment(&data, 9, 1);
    assert_eq!(one[10 + 8], L9_FLAGS | BANDS);
    for threads in [2, 3, 4, 16] {
        assert_eq!(segment(&data, 9, threads), one, "encode with {threads} threads");
    }
    for threads in [1, 2, 4, 16] {
        assert_eq!(unsegment(&one, data.len(), 9, threads).unwrap(), data, "decode with {threads} threads");
    }
}

#[test]
fn lzp_and_bands_combine() {
    let data = repeats(3 * MIB, 8);
    let blk = <CbCodec as Block>::encode(&data, 9);
    assert_eq!(blk[8], L9_FLAGS | LZP | BANDS);
    let bwt_n = get_u32(&blk[9..]) as usize;
    assert!((2 * MIB..3 * MIB).contains(&bwt_n), "LZP length {bwt_n}");
    assert_eq!(blk, band_block(&data, Some((20, 128)), &even(bwt_n, 2)));
    for threads in [1, 4] {
        assert_eq!(decode_mt(&blk, data.len(), 9, threads).unwrap(), data, "{threads} threads");
    }
}

#[test]
fn legacy_unbanded_l9_blocks_still_decode() {
    // What the previous encoder wrote for an input that is now coded in bands.
    let data = words(2 * MIB + 77, 17);
    let blk = compress_block_impl(&data, 9, None, false, None);
    assert_eq!(blk[8], L9_FLAGS);
    for threads in [1, 16] {
        assert_eq!(decode_mt(&blk, data.len(), 9, threads).unwrap(), data, "{threads} threads");
    }
}

#[test]
fn bands_cut_anywhere_decode() {
    // The decoder takes the band lengths from the table, not from the encoder's rule.
    let n = 2 * MIB + 3;
    let data = words(n, 19);
    for bounds in [vec![MIB, n], vec![n - MIB, n], vec![MIB / 2 + 1, n]] {
        let blk = band_block(&data, None, &bounds);
        for threads in [1, 2] {
            assert_eq!(decode_mt(&blk, n, 9, threads).unwrap(), data, "{bounds:?} {threads}T");
        }
    }
}

#[test]
fn band_tables_are_validated_before_decoding() {
    let n = 2 * MIB + 1000;
    let data = words(n, 23);
    let good = band_block(&data, None, &even(n, 2));
    assert_eq!(decode(&good, n, 9).unwrap(), data);
    let reject = |blk: &[u8], level: i32, what: &str| {
        let r = std::panic::catch_unwind(|| decode_mt(blk, n, level, 2));
        let r = r.unwrap_or_else(|_| panic!("panic on {what}"));
        assert!(r.is_err(), "{what} accepted at level {level}");
    };
    let set_u32 = |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    // Band count: none, one, more than the BWT length allows (3 bands need 3 MiB), past the cap.
    for k in [0u8, 1, 3, 4, 5, 8, 255] {
        let mut b = good.clone();
        b[TABLE] = k;
        reject(&b, 9, &format!("band count {k}"));
    }
    // A table that respects every length but has more bands than 1 MiB each allows.
    let three = band_block(&data, None, &even(n, 3));
    reject(&three, 9, "3 bands over 2 MiB");
    // Band lengths: zero, not summing to bwt_n (both ways), overflowing.
    let raw0 = TABLE + 1;
    let raw1 = TABLE + 1 + 8;
    for (at, v) in [(raw0, 0u32), (raw0, (n / 2 + 1) as u32), (raw0, (n / 2 - 1) as u32), (raw1, u32::MAX)] {
        let mut b = good.clone();
        set_u32(&mut b, at, v);
        reject(&b, 9, &format!("band length {v} at {at}"));
    }
    // Coded lengths: zero, not summing to what follows the table (both ways), overflowing.
    let comp0 = TABLE + 1 + 4;
    let comp1 = TABLE + 1 + 12;
    let c0 = get_u32(&good[comp0..]);
    for (at, v) in [(comp0, 0u32), (comp0, c0 + 1), (comp0, c0 - 1), (comp1, 0), (comp1, u32::MAX)] {
        let mut b = good.clone();
        set_u32(&mut b, at, v);
        reject(&b, 9, &format!("coded length {v} at {at}"));
    }
    // Bands at levels whose entropy coder never uses them.
    for (level, entropy) in [(7, 2u8), (5, 2), (4, 1)] {
        let mut b = good.clone();
        b[8] = BANDS | (entropy << 3);
        reject(&b, level, "bands below level 8");
    }
    // The flag of a raw part, on blocks that have none.
    for f in [0x80u8, 0x80 | BANDS] {
        let mut b = good.clone();
        b[8] = L9_FLAGS | f;
        reject(&b, 9, &format!("flags {f:#x}"));
    }
    // An unbanded block flagged as banded, and a banded block without the flag.
    let mut b = compress_block_impl(&data, 9, None, false, None);
    b[8] |= BANDS;
    reject(&b, 9, "legacy block flagged with bands");
    // Without the flag the table reads as an ultra CM stream: the block must not decode to
    // the data (the segment CRC then rejects whatever it yields).
    let mut b = good.clone();
    b[8] &= !BANDS;
    assert!(decode_mt(&b, n, 9, 2).map_or(true, |d| d != data), "banded block without the flag");
}

#[test]
fn truncated_banded_blocks_fail_cleanly() {
    let n = 2 * MIB + 10;
    let data = words(n, 29);
    let good = band_block(&data, None, &even(n, 2));
    let cuts: Vec<usize> = (9..good.len()).step_by((good.len() / 61).max(1)).chain(9..TABLE + 20).collect();
    for cut in cuts {
        let mut b = good[..cut].to_vec();
        // Keep the payload length consistent so the codec reads the truncated stream itself.
        let payload = (cut - 9) as u32;
        b[0..4].copy_from_slice(&payload.to_le_bytes());
        let r = std::panic::catch_unwind(|| decode_mt(&b, n, 9, 2));
        let r = r.unwrap_or_else(|_| panic!("panic on a {cut}-byte block"));
        assert!(r.is_err(), "cut at {cut} accepted");
    }
}

#[test]
fn ub_streams_reject_the_band_and_unknown_flag_bits() {
    // UB v3 streams never carry bands: their decoders must refuse bits 0x40 and 0x80 rather
    // than ignore them. The first block's flags follow the 24-byte header at offset 8.
    let data = words(300_000, 31);
    let ub = compress(&data, 8, 1);
    assert_eq!(decompress(&ub, 1).unwrap(), data);
    let at = UB_HEADER_SIZE + 8;
    assert_ne!(ub[at] >> 3 & 7, 0, "first block is coded");
    for f in [0x40u8, 0x80] {
        let mut bad = ub.clone();
        bad[at] |= f;
        assert!(decompress(&bad, 1).is_err(), "UB flags {f:#x} accepted");
    }
}

#[test]
fn tiny_and_short_segments_roundtrip_at_every_thread_count() {
    for len in [0usize, 1, 2, 5, 4096, 70_000] {
        let data = words(len, len as u64 + 1);
        if len == 0 {
            continue; // `encode_for_tier` stores empty segments before any codec runs.
        }
        let seg = segment(&data, 9, 1);
        assert_eq!(segment(&data, 9, 16), seg, "len {len}");
        for threads in [1, 16] {
            assert_eq!(unsegment(&seg, len, 9, threads).unwrap(), data, "len {len} {threads}T");
        }
    }
}
