//! Each vector step against the scalar code, then whole streams.

use super::super::{
    DT_TABLE, ExpTree, FixedShareQ15, UltraApm, bwt_cm_ultra_decode, bwt_cm_ultra_decode_scalar,
    bwt_cm_ultra_encode, bwt_cm_ultra_encode_scalar, fast_prob15, fr_div_fast, fr_warmup_lam,
    has_ultra_avx2,
};
use super::*;

/// SplitMix64: every bit of the output is usable.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u32) -> u32 {
        (((self.next() >> 32) * n as u64) >> 32) as u32
    }
}

#[target_feature(enable = "avx2")]
fn load(x: &[u32; 8]) -> __m256i {
    // SAFETY: 32 readable bytes, no alignment needed.
    unsafe { _mm256_loadu_si256(x.as_ptr() as *const __m256i) }
}

#[target_feature(enable = "avx2")]
fn lanes(v: __m256i) -> [u32; 8] {
    let mut x = [0u32; 8];
    // SAFETY: 32 writable bytes, no alignment needed.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr() as *mut __m256i, v) };
    x
}

#[target_feature(enable = "avx2")]
fn quad(x: [u32; 4]) -> __m128i {
    _mm_setr_epi32(x[0] as i32, x[1] as i32, x[2] as i32, x[3] as i32)
}

#[target_feature(enable = "avx2")]
fn quad_lanes(v: __m128i) -> [u32; 4] {
    let x = lanes(_mm256_zextsi128_si256(v));
    [x[0], x[1], x[2], x[3]]
}

/// Values around every power of two and every rounding step of an `f32`, below `2^31`.
fn edge_values() -> Vec<u32> {
    let mut v: Vec<u32> = (1..=2048).collect();
    for k in 11..=31u32 {
        let top = 1u64 << k;
        for step in [1, 1 << k.saturating_sub(24), 1 << k.saturating_sub(23), top / 2] {
            for d in 0..=4 {
                v.extend([top.saturating_sub(d * step), top + d * step].map(|x| x as u32));
            }
        }
    }
    v.retain(|&x| (1..1 << 31).contains(&x));
    v
}

#[test]
fn lzcnt_matches_leading_zeros() {
    if !has_ultra_avx2() {
        return;
    }
    let mut v = edge_values();
    let mut rng = Rng(1);
    v.extend((0..40_000).map(|_| ((rng.next() as u32) >> (1 + rng.below(30))).max(1)));
    v.resize(v.len().next_multiple_of(8), 1);
    for x in v.as_chunks::<8>().0 {
        // SAFETY: the CPU has AVX2.
        let got = unsafe { lanes(lzcnt31x8(load(x))) };
        assert_eq!(got, x.map(u32::leading_zeros), "{x:?}");
    }
}

/// Every lane value there is: seconds in release, minutes in debug.
#[test]
#[cfg_attr(debug_assertions, ignore = "2^31 values: release only")]
fn lzcnt_matches_leading_zeros_exhaustive() {
    #[target_feature(enable = "avx2")]
    fn run() {
        for base in (0..1u32 << 31).step_by(8) {
            let x: [u32; 8] = core::array::from_fn(|k| (base + k as u32).max(1));
            let want = load(&x.map(u32::leading_zeros));
            let same = _mm256_cmpeq_epi32(lzcnt31x8(load(&x)), want);
            assert_eq!(_mm256_movemask_epi8(same), -1, "lanes from {base}");
        }
    }
    if has_ultra_avx2() {
        // SAFETY: the CPU has AVX2.
        unsafe { run() };
    }
}

#[test]
fn reciprocals_match_the_table() {
    if !has_ultra_avx2() {
        return;
    }
    for first in (512..1024u32).step_by(8) {
        let d: [u32; 8] = core::array::from_fn(|k| first + k as u32);
        // SAFETY: the CPU has AVX2.
        let got = unsafe { lanes(recip(load(&d))) };
        assert_eq!(got, d.map(|d| RECIP_TABLE[d as usize - 512]));
    }
}

#[test]
fn prob15_matches_scalar() {
    if !has_ultra_avx2() {
        return;
    }
    let mut rng = Rng(2);
    let mut cases = Vec::new();
    for den in edge_values().into_iter().filter(|&d| d >= 2) {
        let some = 1 + rng.below(den);
        cases.extend([0, 1, den / 3, den / 2, den - 1, den, some].map(|num| (num, den)));
    }
    for _ in 0..40_000 {
        let den = ((rng.next() as u32) >> (1 + rng.below(28))).max(2);
        cases.push((rng.below(den + 1), den));
    }
    cases.resize(cases.len().next_multiple_of(8), (1, 2));
    for c in cases.as_chunks::<8>().0 {
        let (num, den): ([u32; 8], [u32; 8]) =
            (core::array::from_fn(|k| c[k].0), core::array::from_fn(|k| c[k].1));
        let want: [u32; 8] = core::array::from_fn(|k| fast_prob15(num[k], den[k], &RECIP_TABLE));
        // SAFETY: the CPU has AVX2.
        let (all, three) = unsafe {
            let few = prob15x3(quad([num[0], num[1], num[2], 1]), quad([den[0], den[1], den[2], 2]));
            (lanes(prob15x8(load(&num), load(&den))), quad_lanes(few))
        };
        assert_eq!(all, want, "{c:?}");
        assert_eq!(three[..3], want[..3], "{c:?}");
    }
}

/// Every count, with probabilities over the whole range.
#[test]
fn map_updates_match_scalar() {
    if !has_ultra_avx2() {
        return;
    }
    let edge = [0, 1, 2, 63, 64, 65, (1 << 21) - 1, 1 << 21, (1 << 22) - 64, (1 << 22) - 1];
    for (bit, by) in BY_BIT.iter().enumerate() {
        for n in 0..256u32 {
            let probs: Vec<u32> = edge.into_iter().chain((n..1 << 22).step_by(4099)).collect();
            for p in probs.chunks(8) {
                let e: [u32; 8] = core::array::from_fn(|k| p.get(k).unwrap_or(&0) << 10 | n);
                // SAFETY: the CPU has AVX2.
                let got = unsafe { lanes(train_maps(load(&e), by)) };
                let mut map = StateMap { t: [0; 256] };
                map.t[..8].copy_from_slice(&e);
                for s in 0..8 {
                    map.upd(s, bit as i32, &DT_TABLE);
                }
                assert_eq!(got, map.t[..8], "bit {bit}, count {n}, from {}", p[0]);
            }
        }
    }
}

#[test]
fn mixer_errors_match_scalar() {
    if !has_ultra_avx2() {
        return;
    }
    // The longest input: twelve of 2047, and 256.
    const MOST: u32 = (12 * 2047 * 2047 + 256 * 256) >> 12;
    let xn2s: Vec<u32> = (0..=MOST).step_by(293).chain([1, MOST - 1, MOST]).collect();
    let visits = [0u16, 2047, 2048, 8191, 8192];
    for p in 1..4096i32 {
        for &xn2 in &xn2s {
            for v in visits.windows(3) {
                let stored = |k: usize| (VIS0 + v[k] as i16) as u32;
                let lam: [i32; 3] =
                    core::array::from_fn(|k| fr_warmup_lam(&mut v[k].clone(), 2048, 8192, 3072, 6144, 12288));
                for (bit, by) in BY_BIT.iter().enumerate() {
                    // SAFETY: the CPU has AVX2.
                    let (got_div, got_tab) = unsafe {
                        let lam = warmup(quad([stored(0), stored(1), stored(2), 0]));
                        (
                            quad_lanes(fisher_rao::<false>(quad([p as u32; 4]), lam, quad([xn2; 4]), by)),
                            quad_lanes(fisher_rao::<true>(quad([p as u32; 4]), lam, quad([xn2; 4]), by)),
                        )
                    };
                    for k in 0..3 {
                        let var = (p as u64 * (4096 - p) as u64 * xn2 as u64) >> 24;
                        let want = fr_div_fast(((bit as i32) * 4096 - p) << 12, lam[k] + var as i32, &RECIP_TABLE);
                        assert_eq!(got_div[k] as i16, want, "div p {p} xn2 {xn2} visits {} bit {bit}", v[k]);
                        assert_eq!(got_tab[k] as i16, want, "tab p {p} xn2 {xn2} visits {} bit {bit}", v[k]);
                    }
                }
            }
        }
    }
}

#[test]
fn mean_matches_signed_division() {
    for sum in 0..=3 * 4095usize {
        assert_eq!(mean3(sum) as i32, (sum as i32 - 6144) / 3 + 2048);
    }
}

/// Every cell value, at the rates of both decisions.
#[test]
fn apm_steps_match_scalar() {
    if !has_ultra_avx2() {
        return;
    }
    let mut apm = UltraApm::<1>::new();
    for a in 0..=32767u16 {
        let b = (a as u32 * 40503 % 32768) as u16;
        for (bit, by) in BY_BIT.iter().enumerate() {
            let got = |rate: [i16; 2]| {
                let cells = [a, b, b, a];
                // SAFETY: the CPU has AVX2, and `cells` holds two pairs.
                unsafe {
                    let rate = _mm_setr_epi16(rate[0], rate[0], rate[1], rate[1], 0, 0, 0, 0);
                    let new = apm_train(apm_cells(cells.as_ptr(), cells.as_ptr().add(2)), by, rate);
                    let [x, y, ..] = quad_lanes(new);
                    [x as u16, (x >> 16) as u16, y as u16, (y >> 16) as u16]
                }
            };
            let mut want = |a: u16, b: u16, rate: i32| {
                let frac = (a & 127) as i32;
                (apm.t[0][16], apm.t[0][17]) = (a, b);
                let p = apm.p(0, frac);
                apm.upd(bit as i32, rate);
                // SAFETY: two cells.
                assert_eq!(unsafe { apm_p([a, b].as_ptr(), frac as usize) }, p);
                [apm.t[0][16], apm.t[0][17]]
            };
            let (six, seven) = ([want(a, b, 6), want(b, a, 6)], want(b, a, 7));
            assert_eq!(got([1 << 10; 2]), *six.as_flattened(), "cells {a} {b} bit {bit}");
            assert_eq!(got([1 << 10, 1 << 9])[2..], seven, "cells {b} {a} bit {bit}");
        }
    }
}

/// The interleaved trees against three `ExpTree`, through many rescales, and the inputs of a node.
#[test]
fn trees_and_shares_match_scalar() {
    if !has_ultra_avx2() {
        return;
    }
    let rt = &RECIP_TABLE;
    let mut rng = Rng(3);
    for symbols in [1, 2, 40, 256] {
        let mut want = [ExpTree::new(3, 1), ExpTree::new(6, 1), ExpTree::new(9, 1)];
        let mut got = Trees { t: [[0; 4]; 512], inc: [256, 256, 256, 0] };
        let mut slots = [FixedShareQ15::new(); 8];
        let mut fs = [[16384 | 16384 << 16; 2]; 8];
        for step in 0..60_000 {
            let c = rng.below(symbols) as u8;
            let run = 1 + rng.below(30);
            let mult = [run.min(6), run.min(12), run.min(24)];
            for (t, m) in want.iter_mut().zip(mult) {
                t.add(c, m);
            }
            // SAFETY: the CPU has AVX2.
            unsafe { got.add(c, quad([mult[0], mult[1], mult[2], 0])) };
            if step % 64 != 0 {
                continue;
            }
            for (k, t) in want.iter().enumerate() {
                assert!((1..512).all(|i| got.t[i][k] == t.t[i]), "tree {k}, step {step}");
                assert_eq!(got.inc[k], t.inc);
            }
            let (c1, target) = (c, c ^ (1 + rng.below(255)) as u8);
            let mut pairs = [0x0001_0001_0001_0001u64; 8];
            for bpos in 0..8 {
                let node = (256 | target as usize) >> (8 - bpos);
                let eq = node == (256 | c1 as usize) >> (8 - bpos);
                if bpos == 7 && eq {
                    break;
                }
                let one = eq && c1 >> (7 - bpos) & 1 != 0;
                let p = want.each_ref().map(|t| t.prob_bit15(node, bpos, c1, t.leaf(c1), eq, rt));
                let (pf, ps) = slots[bpos].predict(p[0], p[2]);
                let mut out = Nodes { ix: [[0; 8]; 8], pair: [[0; 2]; 8] };
                let two = bpos / 2;
                let row = |i: usize, drop: bool| -> [u32; 8] {
                    core::array::from_fn(|k| {
                        got.t[i][k % 4] - if drop { got.t[256 + c1 as usize][k % 4] } else { 0 }
                    })
                };
                let sm = core::array::from_fn(|k| (got.inc[k % 4] >> (1 + bpos)) + 1);
                let w = core::array::from_fn(|k| fs[bpos][k % 2]);
                // SAFETY: the CPU has AVX2.
                unsafe {
                    node_inputs(load(&row(node, eq)), load(&row(2 * node + 1, one)), load(&sm), load(&w), &mut out, two);
                }
                for half in &out.ix[2 * two..][..2] {
                    let ix = [half[0], half[1], half[2], half[4], half[5]].map(u32::from);
                    assert_eq!(ix, [p[0], p[1], p[2], pf, ps].map(|p| p >> 3), "node {node}, step {step}");
                }
                pairs[bpos] = out.pair[2 * two + 1][0];
                slots[bpos].update(i32::from(target >> (7 - bpos) & 1), rt);
            }
            // SAFETY: the CPU has AVX2.
            unsafe {
                let experts = [0, 1].map(|k| _mm256_loadu_si256((pairs.as_ptr() as *const __m256i).add(k)));
                train_shares(&mut fs, experts, c1, target);
            }
            assert_eq!(fs, slots.map(|s| [s.w0, s.w1].map(|w| w | (32768 - w) << 16)), "step {step}");
        }
    }
}

/// The helpers of `qlfc` with their own target features, against plain loops.
#[test]
fn qlfc_helpers_match_plain_loops() {
    if !has_ultra_avx2() {
        return;
    }
    let mut rng = Rng(6);
    let mut mtf: [u8; 256] = core::array::from_fn(|i| i as u8);
    for step in 0..255 * 40 {
        // Every rank, on a table that the earlier ones have mixed.
        let rank = 1 + step * 7 % 255;
        let target = mtf[rank];
        let mut want = mtf;
        want[..=rank].rotate_right(1);
        // SAFETY: the CPU has AVX2.
        unsafe {
            assert_eq!(mtf_find_avx2(&mtf, target), rank);
            mtf_move_to_front_avx2(&mut mtf, rank, target);
        }
        assert_eq!(mtf, want, "rank {rank}");
    }
    for len in 0..200usize {
        for (start, tail) in [(0, 0), (1, 1), (5, 40)] {
            let mut l = vec![7u8; start + len + tail];
            l[..start].fill(1);
            l[start + len..].fill(9);
            // SAFETY: `l` is readable up to its length, and the CPU has AVX2.
            let run = |n: usize| unsafe { scan_run_avx2(l.as_ptr(), start, n, 7) as usize };
            assert_eq!(run(l.len()), len);
            assert_eq!(run(start + len / 2), len / 2);
            if len > 0 {
                let mut out = vec![3u8; start + len + 40];
                // SAFETY: `start + len` bytes are writable.
                unsafe { write_run(out.as_mut_ptr().add(start), 7, len) };
                assert!(out[..start].iter().chain(&out[start + len..]).all(|&b| b == 3), "length {len}");
                assert!(out[start..][..len].iter().all(|&b| b == 7), "length {len}");
            }
        }
    }
    for _ in 0..20_000 {
        let w: [i32; 4] = core::array::from_fn(|_| rng.next() as i32 >> 8);
        let [x0, x1, x2, x3] = core::array::from_fn(|_| rng.below(4095) as i32 - 2047);
        let (bit, p, lr) = (rng.below(2) as i32, 1 + rng.below(32767), 14 + rng.below(7) as i32);
        let (mut got, err) = (Mix4 { w }, (bit << 15) - p as i32);
        // SAFETY: the CPU has AVX2.
        unsafe { got.upd_sse41(x0, x1, x2, x3, bit, p, lr) };
        let want: [i32; 4] = core::array::from_fn(|k| {
            w[k] + ((err * [x0, x1, x2, x3][k] + (1 << (lr - 1))) >> lr)
        });
        assert_eq!(got.w, want);
    }
}

/// The branchless range coder steps against the plain ones, on whole and on cut streams.
#[test]
fn branchless_range_coder_matches() {
    let mut rng = Rng(4);
    for skew in 0..15 {
        let bits: Vec<(i32, u32)> = (0..60_000)
            .map(|_| {
                // Up to `2^-15`: a bit then emits four bytes at once.
                let p = (rng.below(32767) >> rng.below(skew + 1)) + 1;
                let p = if rng.below(2) == 0 { p } else { 32768 - p };
                (i32::from(rng.below(32768) < p) ^ i32::from(rng.below(50) == 0), p)
            })
            .collect();
        let (mut plain, mut fast) = (Vec::new(), Vec::new());
        let (mut a, mut b) = (BinEnc::new(&mut plain), BinEnc::new(&mut fast));
        for &(bit, p) in &bits {
            a.encode(bit, p);
            b.encode_branchless(bit, p);
        }
        a.flush();
        b.flush();
        drop((a, b));
        assert!(plain == fast, "skew {skew}");
        for cut in [0, 1, 3, 4, 5, 1000] {
            let inp = &plain[..plain.len() - cut];
            let (mut a, mut b) = (BinDec::new(inp), BinDec::new(inp));
            for (k, &(bit, p)) in bits.iter().enumerate() {
                let want = a.decode(p);
                assert_eq!(b.decode_branchless(p), want, "skew {skew} cut {cut} bit {k}");
                assert!(cut > 0 || want == bit);
            }
        }
    }
}

type Encode = fn(&[u8], &mut Vec<u8>);
type Decode = fn(&[u8], &mut [u8]) -> bool;

#[test]
fn streams_match_scalar_and_decode() {
    check_streams(
        [bwt_cm_ultra_encode_scalar, bwt_cm_ultra_encode],
        [bwt_cm_ultra_decode_scalar, bwt_cm_ultra_decode],
    );
}

/// Whole, damaged and cut streams of a coder: its scalar form, then the one picked for the CPU.
pub(in super::super::super) fn check_streams(encoders: [Encode; 2], decoders: [Decode; 2]) {
    let [encode_scalar, encode] = encoders;
    let [decode_scalar, decode] = decoders;
    let mut rng = Rng(5);
    let mut inputs: Vec<Vec<u8>> = (0..=33u8).map(|n| (0..n).map(|k| k.wrapping_mul(51)).collect()).collect();
    // Every symbol after every other.
    inputs.push((0..=255u8).flat_map(|a| (0..=255u8).flat_map(move |b| [a, b])).collect());
    inputs.push(vec![0; 70_000]);
    inputs.push((0..60_000u32).map(|k| (k / 7) as u8).collect());
    inputs.push((0..60_000u32).map(|k| (k * 167) as u8).collect());
    // Neighbours that differ in the last bit only: that bit is often not coded.
    inputs.push((0..40_000).map(|_| b'`' + rng.below(2) as u8).collect());
    for symbols in [3, 40, 256] {
        inputs.push((0..60_000).map(|_| rng.below(symbols) as u8).collect());
    }
    // Skewed symbols in runs, like a BWT output.
    let mut runs = Vec::new();
    while runs.len() < 120_000 {
        let c = (rng.below(16) * rng.below(16)) as u8;
        let most = 1 << rng.below(9);
        let len = 1 + rng.below(most) as usize;
        runs.extend(std::iter::repeat_n(c, len));
    }
    inputs.push(runs);

    for l in &inputs {
        let n = l.len();
        let (mut plain, mut picked) = (Vec::new(), Vec::new());
        encode_scalar(l, &mut plain);
        encode(l, &mut picked);
        assert!(picked == plain, "streams differ, {n} bytes");
        let (mut back, mut back_scalar) = (vec![0; n], vec![0; n]);
        assert!(decode(&plain, &mut back) && back == *l, "{n} bytes");
        assert!(decode_scalar(&plain, &mut back_scalar) && back_scalar == *l, "{n} bytes");

        // Damaged streams: both decoders write the same bytes, or both refuse.
        for _ in 0..4 {
            let mut bad = plain.clone();
            if let Some(at) = (!bad.is_empty()).then(|| rng.below(bad.len() as u32) as usize) {
                bad[at] ^= 1 << rng.below(8);
                bad.truncate(bad.len() - rng.below(1 + bad.len() as u32 / 2) as usize);
            }
            back.fill(0);
            back_scalar.fill(0);
            let same = decode(&bad, &mut back) == decode_scalar(&bad, &mut back_scalar);
            assert!(same && back == back_scalar, "damaged stream, {n} bytes");
        }
    }
}
