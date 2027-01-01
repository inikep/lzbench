//! LZP before BWT in bounded Balanced segments (`CbCodec`, levels 8 and 9).
//!
//! The blocks under test are built from the codec's own stages, so the wire layout checked
//! here does not depend on the encoder's gate.

use super::*;
use crate::traits::Block;

const L9_FLAGS: u8 = 4 << 3;
const LZP: u8 = 4;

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

/// Noise over `symbols` letters in which every `period`-th 4 KiB chunk repeats an earlier one.
fn repeats(len: usize, seed: u64, symbols: u32, period: usize) -> Vec<u8> {
    const CHUNK: usize = 4096;
    let fresh = noise(len, seed, symbols);
    let mut out = Vec::with_capacity(len);
    let mut pick = seed | 1;
    for (i, c) in fresh.chunks(CHUNK).enumerate() {
        if i > 0 && i % period == 0 && c.len() == CHUNK {
            pick = pick.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let src = ((pick >> 33) as usize % i) * CHUNK;
            out.extend_from_within(src..src + CHUNK);
        } else {
            out.extend_from_slice(c);
        }
    }
    out
}

/// Records of `noisy` letters then `zeros` zero bytes: LZP removes most of every zero run,
/// but the plain BWT codes the runs better.
fn zero_runs(len: usize, seed: u64, noisy: usize, zeros: usize) -> Vec<u8> {
    let fresh = noise(len, seed, 64);
    let mut out = Vec::with_capacity(len + noisy + zeros);
    let mut k = 0;
    while out.len() < len {
        out.extend_from_slice(&fresh[k..k + noisy]);
        out.resize(out.len() + zeros, 0);
        k = (k + noisy) % (len - noisy);
    }
    out.truncate(len);
    out
}

/// Image-like rows of `width` bytes: each row repeats the previous one with `changes`
/// bytes replaced. LZP removes most of every row, but the plain BWT codes them better.
fn rows(len: usize, width: usize, changes: usize) -> Vec<u8> {
    let mut v = noise(width, 7, 0);
    let pert = noise(len, 11, 0);
    let mut pi = 0;
    while v.len() < len {
        let s = v.len() - width;
        let mut row = v[s..s + width].to_vec();
        for _ in 0..changes {
            let pos = (pert[pi] as usize * 256 + pert[pi + 1] as usize) % width;
            row[pos] = pert[pi + 2];
            pi = (pi + 3) % (pert.len() - 3);
        }
        v.extend_from_slice(&row);
    }
    v.truncate(len);
    v
}

/// Records of `record` fresh letters whose first `copy` bytes repeat an earlier fresh stretch.
fn copies(len: usize, record: usize, copy: usize) -> Vec<u8> {
    let mut v = noise(len, 0x2B, 64);
    let fresh = v.clone();
    let mut pick = 1u64;
    for start in (record..len - record).step_by(record) {
        pick = pick.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let src = (pick >> 33) as usize % (start / record) * record;
        v[start..start + copy].copy_from_slice(&fresh[src..src + copy]);
    }
    v
}

/// A bounded block of `data` coded through LZP `(hash_bits, min_len)`, BWT and ultra CM.
fn lzp_block(data: &[u8], hash_bits: i32, min_len: u8) -> Vec<u8> {
    let (buf, esc) = lzp_encode(data, hash_bits, min_len).expect("LZP applies");
    let (l, bres) = bwt_forward(&buf);
    let mut blk = vec![0u8; 9];
    put_u32(&mut blk, buf.len() as u32);
    blk.extend_from_slice(&[esc, hash_bits as u8, min_len]);
    put_u32(&mut blk, bres.primary);
    blk.push(bres.num_stripes);
    if bres.num_stripes == 8 {
        for &st in &bres.stripes {
            put_u32(&mut blk, st);
        }
    }
    bwt_cm_ultra_encode(&l, &mut blk);
    let payload = (blk.len() - 9) as u32;
    blk[0..4].copy_from_slice(&payload.to_le_bytes());
    blk[4..8].copy_from_slice(&(data.len() as u32).to_le_bytes());
    blk[8] = LZP | L9_FLAGS;
    blk
}

fn plain_block(data: &[u8], level: i32) -> Vec<u8> {
    compress_block_impl(data, level, None, false, Some(&SpareThreads::new(0)))
}

/// Share of `data` (per mille) that LZP hash 20 / min_len 128 removes.
fn removed_permille(data: &[u8]) -> usize {
    lzp_encode(data, 20, 128).map_or(0, |(b, _)| (data.len() - b.len()) * 1000 / data.len())
}

fn decode(blk: &[u8], len: usize, level: i32) -> Result<Vec<u8>> {
    <CbCodec as Block>::decode(blk, len, level)
}

#[test]
fn l9_takes_lzp_when_it_removes_a_moderate_share() {
    let data = repeats(2 << 20, 0x51, 64, 8);
    let r = removed_permille(&data);
    assert!((16..=200).contains(&r), "removed {r} per mille");
    for level in [8, 9] {
        let blk = <CbCodec as Block>::encode(&data, level);
        assert_eq!(blk[8], LZP | L9_FLAGS, "level {level}");
        assert_eq!(blk, lzp_block(&data, 20, 128), "level {level}");
        assert_eq!(decode(&blk, data.len(), level).unwrap(), data);
    }
}

#[test]
fn l9_codes_each_segment_once_in_its_smaller_form() {
    const N: usize = 1 << 20;
    let mut far = noise(N, 0x31, 64);
    far.copy_within(..N / 4, N - N / 4);
    // LZP shortens all of these, by 1/16 to 3/4. Which form codes smaller does not follow from
    // that, but the LZP pass tells before anything is coded.
    let inputs = [
        ("near-identical rows", rows(N, 512, 8), false),
        ("longer rows", rows(N, 2048, 8), false),
        ("records with zero runs", zero_runs(N, 0x77, 200, 600), false),
        ("half of the chunks repeated", repeats(N, 0x99, 64, 2), true),
        ("a distant duplicate", far, true),
        ("a few short copies", copies(N, 1024, 140), true),
        ("copies of copies", copies(N, 256, 200), true),
    ];
    for (what, data, lzp_wins) in &inputs {
        let (plain, lzp) = (plain_block(data, 9), lzp_block(data, 20, 128));
        let sizes = format!("{what}: plain {}, LZP {}", plain.len(), lzp.len());
        assert_eq!(lzp.len() < plain.len(), *lzp_wins, "{sizes}");
        let (blk, clock) = stage_clock::capture(|| <CbCodec as Block>::encode(data, 9));
        assert!(blk == if *lzp_wins { lzp } else { plain }, "{sizes}, coded {}", blk.len());
        assert_eq!(decode(&blk, N, 9).unwrap(), *data, "{what}");
        let sorted: u64 = clock.iter().map(|(_, s)| s.size("bwt_n")).sum();
        assert!(sorted <= N as u64, "{what}: {sorted} bytes went through the BWT");
    }
}

#[test]
fn the_pass_counts_what_matches_save() {
    let close = |got: f64, want: f64| assert!((got / want - 1.0).abs() < 0.03, "{got} for {want}");
    // The same 300-byte stretch after 700 fresh letters each time, `copies` times in a row. A
    // distinct byte before each one keeps them all matched to the copy just before.
    let mean = |stretch: &[u8], copies: usize| {
        let mut v = noise(64 << 10, 0x71, 64);
        v[..300].copy_from_slice(stretch);
        for i in 1..=copies {
            v[i * 1000 - 1] = i as u8;
            v[i * 1000..i * 1000 + 300].copy_from_slice(stretch);
        }
        let s = lzp::lzp_pass::<true>(&v, 20, 128).unwrap();
        assert_eq!(s.matches as usize, copies);
        s.novelty as f64 / 256.0 / copies as f64
    };
    // 63 of 64 letters differ from the one before: one copy saves about its 296 matched bytes.
    let fresh = noise(300, 0x15, 64);
    let once = mean(&fresh, 1);
    close(once, 296.0 * 63.0 / 64.0);
    // Letters in pairs: every second byte repeats the one before and counts for nothing.
    let pairs: Vec<u8> = fresh[..150].iter().flat_map(|&b| [b, b]).collect();
    close(mean(&pairs, 1), once / 2.0);
    // The k-th copy saves 1 / sqrt(k) as much.
    for copies in [2, 8, 60] {
        let law = (1..=copies).map(|k| 1.0 / (k as f64).sqrt()).sum::<f64>() / copies as f64;
        close(mean(&fresh, copies), once * law);
    }

    // Contexts do not predict random letters. They do when every second one follows from the last.
    let missed = |v: &[u8]| {
        let s = lzp::lzp_pass::<true>(v, 20, 128).unwrap();
        s.misses as f64 / s.literals as f64
    };
    let random = noise(256 << 10, 0x19, 16);
    close(missed(&random), 15.0 / 16.0);
    let half: Vec<u8> = random.iter().flat_map(|&b| [b, b ^ 0x20]).collect();
    close(missed(&half), 15.0 / 32.0);
}

#[test]
fn the_score_is_the_unpredicted_part_of_a_match() {
    // 80 bytes a match, a quarter of them missed, and half of that as 3/4 of the input repeats.
    let pass = |len, novelty, misses| {
        let s = lzp::LzpPass { out: vec![0; len], esc: 0, matches: 3, novelty, literals: 1000, misses };
        s.score(10_000)
    };
    assert_eq!(pass(2500, 3 * 80 * 256, 250), 10 * 256);
    assert_eq!(pass(2500, 3 * 80 * 256, 0), 0);
    assert_eq!(pass(9999, 0, 1000), 0);
    // No overflow on the largest segments: every byte new, in one match.
    let s = lzp::LzpPass { out: vec![0; 1], esc: 0, matches: 1, novelty: 256 << 28, literals: 1 << 28, misses: 1 << 28 };
    assert_eq!(s.score(1), 256 << 28);
    let empty = lzp::LzpPass { out: vec![0; 1], esc: 0, matches: 0, novelty: 0, literals: 0, misses: 0 };
    assert_eq!(empty.score(4096), 0);
}

#[test]
fn runs_stay_literal_and_roundtrip() {
    // Full-range noise, so every byte value is frequent but 0x7E, which only appears as one run:
    // it is the escape, and every byte of its run is escaped.
    let mut data = noise(256 << 10, 0x41, 0);
    for b in &mut data {
        if *b == 0x7E {
            *b = 0x7F;
        }
    }
    data[70_000..70_300].fill(0x7E);
    data[90_000..95_000].fill(0);
    data[99_000..99_127].fill(1); // shorter than a match
    data[120_000..120_128 + 4].fill(2); // exactly one
    data.copy_within(10_000..26_000, 200_000);
    data.extend_from_slice(&[0; 777]);
    let (enc, esc) = lzp_encode_segment(&data, 20, 128).expect("the copied stretch pays");
    assert_eq!(esc, 0x7E);
    let zeros = enc.chunk_by(|a, b| a == b).filter(|r| r[0] == 0 && r.len() >= 777).map(<[u8]>::len);
    assert!(zeros.eq([5000, 777]), "runs of zeros are not literal");
    assert_eq!(enc.windows(2).filter(|w| *w == [0x7E, 255]).count(), 300);
    let mut out = vec![0u8; data.len()];
    assert!(lzp_decode(&enc, &mut out, 20, 128, esc));
    assert_eq!(out, data);
    // UB streams keep the plain rule: their runs are matches.
    let (ub, _) = lzp_encode(&data, 20, 128).unwrap();
    assert!(ub.len() + 5000 < enc.len());
}

#[test]
fn nearly_incompressible_segments() {
    // LZP is all that shrinks the first one; nothing shrinks the second, which is stored.
    let few = repeats(1 << 20, 0x61, 0, 32);
    let blk = <CbCodec as Block>::encode(&few, 9);
    assert_eq!(blk[8], LZP | L9_FLAGS);
    assert!(blk.len() < few.len() - few.len() / 64);
    assert_eq!(decode(&blk, few.len(), 9).unwrap(), few);

    let none = noise(1 << 20, 0x61, 0);
    let blk = <CbCodec as Block>::encode(&none, 9);
    assert_eq!((blk[8], blk.len()), (0, 9 + none.len()));
}

#[test]
fn l9_without_lzp_gain_is_the_legacy_block() {
    // Too short for LZP, no repeat at all, and a single run.
    for data in [noise(4095, 3, 64), noise(1 << 20, 5, 64), vec![0; 1 << 16]] {
        for level in [8, 9] {
            let blk = <CbCodec as Block>::encode(&data, level);
            assert_eq!(blk, plain_block(&data, level), "level {level} len {}", data.len());
        }
    }
}

#[test]
fn levels_below_8_never_use_lzp() {
    let data = repeats(1 << 20, 0x51, 64, 8);
    for level in 1..=7 {
        assert_eq!(<CbCodec as Block>::encode(&data, level), plain_block(&data, level), "level {level}");
    }
}

#[test]
fn legacy_plain_blocks_still_decode() {
    // What the previous encoder wrote for an input the gate now codes with LZP.
    let data = repeats(1 << 20, 0x51, 64, 8);
    for level in 1..=9 {
        let blk = plain_block(&data, level);
        assert_eq!(decode(&blk, data.len(), level).unwrap(), data, "level {level}");
    }
}

#[test]
fn lzp_blocks_decode_across_the_accepted_parameters() {
    let data = repeats(1 << 20, 0x33, 64, 4);
    for (hash_bits, min_len) in [(12, 16), (16, 32), (20, 128), (20, 255)] {
        let blk = lzp_block(&data, hash_bits, min_len);
        for level in [8, 9] {
            assert_eq!(decode(&blk, data.len(), level).unwrap(), data, "h{hash_bits} m{min_len} L{level}");
        }
    }
}

#[test]
fn lzp_blocks_reject_bad_flags_and_headers() {
    let data = repeats(1 << 20, 0x33, 64, 4);
    let n = data.len();
    let good = lzp_block(&data, 20, 128);
    let reject = |blk: &[u8], level: i32, what: &str| {
        assert!(decode(blk, n, level).is_err(), "{what} accepted at level {level}");
    };
    // LZP at levels the encoder never uses it, and LZP with the levels' own entropy modes.
    for (level, entropy) in [(7, 2u8), (5, 2), (4, 1), (1, 1)] {
        let mut b = good.clone();
        b[8] = LZP | (entropy << 3);
        reject(&b, level, "LZP below level 8");
    }
    // Pre-filter bits (BCJ = 1, WRT = 2) never appear in bounded segments.
    for filter in [1u8, 2, 3] {
        let mut b = good.clone();
        b[8] |= filter;
        reject(&b, 9, "filter bits");
    }
    // Entropy mode of another level.
    let mut b = good.clone();
    b[8] = LZP | (2 << 3);
    reject(&b, 9, "fast CM mode at L9");
    // Hash bits outside 12..=20, min_len below 16.
    for hb in [0u8, 11, 21, 22, 255] {
        let mut b = good.clone();
        b[14] = hb;
        reject(&b, 9, "hash bits");
    }
    for ml in [0u8, 1, 15] {
        let mut b = good.clone();
        b[15] = ml;
        reject(&b, 9, "min_len");
    }
    // LZP length: zero, shorter than the 4-byte context, not shorter than the segment.
    for bwt_n in [0u32, 3, n as u32, n as u32 + 1, u32::MAX] {
        let mut b = good.clone();
        b[9..13].copy_from_slice(&bwt_n.to_le_bytes());
        reject(&b, 9, "LZP length");
    }
}

#[test]
fn truncated_lzp_blocks_fail_cleanly() {
    let data = repeats(256 << 10, 0x44, 64, 4);
    let good = lzp_block(&data, 20, 128);
    let cuts: Vec<usize> = (9..good.len()).step_by((good.len() / 97).max(1)).chain(9..9 + 16).collect();
    for cut in cuts {
        let mut b = good[..cut].to_vec();
        // Keep the payload length consistent so the codec reads the truncated stream itself.
        let payload = (cut - 9) as u32;
        b[0..4].copy_from_slice(&payload.to_le_bytes());
        let r = std::panic::catch_unwind(|| decode(&b, data.len(), 9));
        let r = r.unwrap_or_else(|_| panic!("panic on a {cut}-byte block"));
        if cut < 9 + 7 + 5 {
            assert!(r.is_err(), "header cut at {cut} accepted");
        }
        // Inconsistent payload length.
        assert!(decode(&good[..cut], data.len(), 9).is_err(), "cut {cut}");
    }
}

#[test]
fn segment_crc_catches_a_wrong_escape_byte() {
    use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};
    let data = repeats(1 << 20, 0x51, 64, 8);
    let plan = MemoryPlan::compute(900 << 20, data.len(), StreamKind::Generic, Tier::Balanced);
    let desc = StreamDescriptor::generic(StreamKind::Generic);
    let seg = crate::encode_for_tier(&data, &desc, &plan, 9, 1).unwrap();
    // Segment header (10 bytes), block header (9), then the LZP header: bwt_n (4), escape.
    assert_eq!(seg[10 + 8], LZP | L9_FLAGS);
    assert_eq!(crate::decode_for_tier(&seg, &desc, &plan, 9, 1).unwrap(), data);
    for flip in [1u8, 0x80, 0xFF] {
        let mut bad = seg.clone();
        bad[10 + 9 + 4] ^= flip;
        assert!(crate::decode_for_tier(&bad, &desc, &plan, 9, 1).is_err(), "escape ^ {flip:#x}");
    }
}

#[test]
fn tiny_segments_roundtrip() {
    use uz_kernels::{MemoryPlan, StreamDescriptor, StreamKind, Tier};
    let desc = StreamDescriptor::generic(StreamKind::Generic);
    for len in [1usize, 3, 4, 5, 4095, 4096, 4097, 70_000] {
        let data = repeats(len, len as u64, 4, 2);
        let plan = MemoryPlan::compute(900 << 20, len.max(1), StreamKind::Generic, Tier::Balanced);
        let seg = crate::encode_for_tier(&data, &desc, &plan, 9, 1).unwrap();
        assert_eq!(crate::decode_for_tier(&seg, &desc, &plan, 9, 1).unwrap(), data, "len {len}");
    }
}

#[test]
fn lzp_escape_edge_cases_roundtrip() {
    let roundtrip = |data: &[u8], what: &str| {
        let (enc, esc) = lzp_encode(data, 20, 128)?;
        let mut out = vec![0u8; data.len()];
        assert!(lzp_decode(&enc, &mut out, 20, 128, esc), "{what}");
        assert_eq!(out, data, "{what}");
        Some(esc)
    };
    // Every byte value equally frequent: the tie goes to the lowest value (0), which is
    // frequent, so every literal 0 is escaped.
    let mut all: Vec<u8> = (0..=255u8).cycle().take(64 << 10).collect();
    all.extend_from_within(..32 << 10);
    assert_eq!(roundtrip(&all, "uniform 256 values"), Some(0));
    // Two rarest bytes tied: the lower one is the escape; both appear inside repeats.
    let mut tie = noise(256 << 10, 9, 0);
    for b in &mut tie {
        if *b == 0x11 || *b == 0x22 {
            *b = 0x33;
        }
    }
    tie[1000] = 0x22;
    tie[2000] = 0x11;
    tie.extend_from_within(..128 << 10);
    assert_eq!(roundtrip(&tie, "tied rare bytes"), Some(0x11));
    // Escape bytes next to and at the end of a match, and as the last input byte.
    let mut edge = noise(128 << 10, 21, 0);
    for b in &mut edge {
        if *b == 0x7F {
            *b = 0x80;
        }
    }
    edge[4999] = 0x7F;
    edge[5000 + 600] = 0x7F;
    let copy = edge[5000..5600].to_vec();
    for _ in 0..16 {
        edge.extend_from_slice(&copy);
    }
    edge.push(0x7F);
    assert_eq!(roundtrip(&edge, "escape at match edges"), Some(0x7F));
}
