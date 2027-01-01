//! The AVX2 symbol steps against the scalar loops, on whole streams.

use super::super::ultra_avx2::tests::check_streams;
use super::super::{bwt_cm_fast_decode, bwt_cm_fast_encode, fast_decode, fast_encode, fast_encode_runs};
use super::{BATCH_BITS, RUNS};

fn encode_scalar(l: &[u8], out: &mut Vec<u8>) {
    fast_encode(l, out, fast_encode_runs);
}

#[test]
fn streams_match_scalar_and_decode() {
    check_streams([encode_scalar, bwt_cm_fast_encode], [fast_decode::<false>, bwt_cm_fast_decode]);
}

/// Both encoders give the same bytes, and these are `l` again.
fn check(l: &[u8], what: &str) {
    let (mut scalar, mut avx2) = (Vec::new(), Vec::new());
    encode_scalar(l, &mut scalar);
    bwt_cm_fast_encode(l, &mut avx2);
    assert!(scalar == avx2, "{what}: other bytes");
    let mut back = vec![0; l.len()];
    assert!(bwt_cm_fast_decode(&avx2, &mut back) && back == l, "{what}: other symbols");
}

/// The encoder takes `RUNS` runs at a time, or fewer that have many bits. The input may end at any
/// place of a batch, and in a run that no symbol ends.
#[test]
fn batches_may_end_anywhere() {
    for runs in [1, 2, RUNS - 1, RUNS, RUNS + 1, 2 * RUNS, 2 * RUNS + 1] {
        for last in [0, 1, 2, 300, 70_000] {
            let mut l: Vec<u8> = (0..runs).map(|i| (i * 7 % 5) as u8).collect();
            let end = l[runs - 1];
            l.resize(runs + last, end);
            check(&l, &format!("{runs} runs, the last one {last} longer"));
        }
    }
    // Runs of 2^12 symbols and more have 25 bits: these batches are full before `RUNS`.
    let long: Vec<u8> = (0..3 * BATCH_BITS / 25).flat_map(|i| vec![(i % 3) as u8; 4096 + i]).collect();
    check(&long, "long runs");
}

/// Symbols behind the first 32 of the move-to-front list have no hint, and symbols next to the one
/// before leave out their last bit.
#[test]
fn far_and_near_symbols() {
    for step in [1usize, 2, 33, 37, 128, 255] {
        let l: Vec<u8> = (0..20_000).map(|i| (i * step + i / 700) as u8).collect();
        check(&l, &format!("steps of {step}"));
    }
    let pairs: Vec<u8> = (0..20_000usize).map(|i| (i / 9 * 6 % 256) as u8 ^ (i % 2) as u8).collect();
    check(&pairs, "pairs that differ in the last bit");
}
