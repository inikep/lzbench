//! The coders of level 3 against their generic form, which the scalar kernels still run.

use super::super::tests::{binary_sample, encode_vec, mixed_sample, scalar_only, slot_stress_input};
use super::*;

/// What `coded` decodes to, with the coder picked for the CPU.
fn decode(coded: &[u8], len: usize) -> Vec<u8> {
    let mut out = vec![0; len];
    decode_level(3, &mut out, &mut Decoder::new(coded), true);
    out
}

/// Both forms code `src` in the same bytes, and decode them.
fn check(src: &[u8], what: &str) {
    let coded = scalar_only(|| encode_vec(3, src, true, None));
    assert!(encode_vec(3, src, true, None) == coded, "{what}, {} bytes: encode", src.len());
    assert!(decode(&coded, src.len()) == src, "{what}, {} bytes: decode", src.len());
    assert!(scalar_only(|| decode(&coded, src.len())) == src, "{what}, {} bytes: generic decode", src.len());
}

#[test]
fn batches_may_end_anywhere() {
    let (text, binary) = (mixed_sample(4 * BATCH), binary_sample(4 * BATCH, 3));
    for len in 0..=3 * BATCH + 1 {
        check(&text[..len], "text");
        check(&binary[..len], "binary");
    }
}

#[test]
fn runs_matches_and_binary_data() {
    check(&slot_stress_input(300_000), "runs that break at every bit");
    check(&binary_sample(300_000, 11), "records");
    check(&[0; 70_000], "zeros");
    check(&[255; 70_000], "ones");
    let period: Vec<u8> = (0..997u32).map(|i| ((i * i) >> 3) as u8).collect();
    check(&period.repeat(100), "a long match");
}

/// Far more contexts than buckets: lines are full, and buckets replaced while others use them.
#[test]
fn a_full_table() {
    let mut data = mixed_sample(2 << 20);
    let mut rng = 5u64;
    data.extend(std::iter::repeat_with(|| {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        b"acgt\n "[(rng >> 61) as usize % 6]
    }).take(1 << 20));
    check(&data, "3 MiB");
}

#[test]
fn damaged_and_short_streams_decode_alike() {
    let src = slot_stress_input(20_000);
    let coded = encode_vec(3, &src, true, None);
    let mut streams = vec![vec![], vec![0; 3], vec![255; 5_000], coded[..coded.len() / 3].to_vec()];
    for at in [0, 5, coded.len() / 2, coded.len() - 1] {
        let mut bad = coded.clone();
        bad[at] ^= 0x24;
        streams.push(bad);
    }
    for stream in streams {
        let len = src.len() + 100;
        assert!(decode(&stream, len) == scalar_only(|| decode(&stream, len)), "{} bytes", stream.len());
    }
}

/// The table finds, fills and replaces the buckets the generic one does.
#[test]
fn buckets_follow_the_generic_table() {
    // `place` and `prep_prefetch` multiply by this odd number: its inverse gives the key of a hash.
    const BY: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut inverse = 1u64;
    for _ in 0..6 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(BY.wrapping_mul(inverse)));
    }
    assert_eq!(BY.wrapping_mul(inverse), 1);

    let mut generic = FastBucketTable::new(16 << 20);
    let mut mem = AlignedBuf::alloc_zeroed(16 << 20);
    let table = Buckets(mem.as_mut_ptr());
    let mut rng = 1u64;
    let mut next = |below: u64| {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) % below
    };
    for _ in 0..200_000 {
        // Three lines, the last one among them, and tags 0 to 8: 0 and 1 are the same.
        let line = [0, 77, (1 << 18) - 1][next(3) as usize];
        let hash = line << 46 | next(1 << 14) << 32 | next(9) << 24 | next(1 << 24);
        let key = hash.wrapping_mul(inverse);
        // SAFETY: both tables have 2^20 buckets, and a bucket 15 states after its first byte.
        unsafe {
            let (a, place) = (generic.find(key), table.place(key));
            let b = Buckets::find(place);
            let (at, line) = (a.offset_from(generic.t) as usize, place.line.offset_from(table.0) as usize);
            assert_eq!(at & !63, line);
            assert_eq!(b.offset_from(place.line), 3 + 15 * (at as isize % 64 / 16));
            assert_eq!(std::slice::from_raw_parts(a.add(1), 15), std::slice::from_raw_parts(b.add(1), 15));
            // Runs, and states of every priority.
            let states = [next(3) * 127 + 1, next(256), next(256)];
            for (node, state) in (1..).zip(states) {
                *a.add(node) = state as u8;
                *b.add(node) = state as u8;
            }
            let node = 4 + next(12) as usize;
            *a.add(node) = next(256) as u8;
            *b.add(node) = *a.add(node);
        }
    }
}
