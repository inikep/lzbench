//! Tests of the levels for CPUs without SIMD
use super::super::tests::{Random, check, random_case};
use super::super::{Compressor, PASSES, PLAIN, compress_bound};
use super::*;
use crate::Format;
use crate::mem::{Junk, spoil};
use alloc::vec;
use alloc::vec::Vec;
use std::format;
use std::string::String;

impl FastPlain {
    /// Puts junk into all that an earlier stream may have changed.
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        let FastPlain { tables, space } = self;
        spoil(tables, junk);
        space.spoil(junk);
    }
}

/// How often to do something, and how often in Miri
fn times(all: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { all }
}

struct Tester(Vec<(u32, Compressor)>);

impl Tester {
    fn new() -> Tester {
        // From the third one on, the levels only differ in numbers.
        let levels = PLAIN + 1..=PLAIN + times(PASSES as usize - 1, 3) as u32;
        Tester(levels.map(|level| (level, Compressor::new(level).unwrap())).collect())
    }

    /// Compresses the input with all levels, and returns the largest size.
    fn test(&mut self, input: &[u8], what: &str) -> usize {
        let mut largest = 0;
        for (level, c) in &mut self.0 {
            let what = format!("level {level}, {what}");
            let mut out = vec![0xa5; compress_bound(Format::Raw, input.len()) + 100];
            let bound = out.len() - 100;
            let size =
                c.compress(Format::Raw, input, &mut out[..bound]).unwrap_or_else(|_| panic!("{what}: too large"));
            assert!(out[bound..].iter().all(|&b| b == 0xa5), "{what}");
            check(&out[..size], input, &what);
            largest = largest.max(size);
        }
        largest
    }
}

/// Bytes that look like text: words from a small dictionary, and sometimes a random one
fn words(r: &mut Random, size: usize) -> Vec<u8> {
    let word =
        |r: &mut Random| (0..1 + r.below(9)).map(|_| b'a' + r.below(26).min(r.below(26)) as u8).collect::<Vec<u8>>();
    let dictionary: Vec<Vec<u8>> = (0..300).map(|_| word(r)).collect();
    let mut v = Vec::new();
    while v.len() < size {
        let w = if r.below(9) == 0 { word(r) } else { dictionary[r.below(300).min(r.below(300))].clone() };
        v.extend(w);
        v.push(b' ');
    }
    v.truncate(size);
    v
}

fn noise(r: &mut Random, size: usize) -> Vec<u8> {
    (0..size).map(|_| r.next() as u8).collect()
}

#[test]
fn random_inputs() {
    let seeds = std::env::var("SEEDS").map_or(times(500, 4) as u64, |s| s.parse().unwrap());
    let mut t = Tester::new();
    for seed in 1..=seeds {
        t.test(&random_case(seed).input, &format!("seed {seed}"));
    }
}

#[test]
fn small_sizes() {
    let mut r = Random(5);
    let mut t = Tester::new();
    let inputs =
        [noise(&mut r, 600), words(&mut r, 600), vec![0; 600], b"abc".repeat(200), b"abcdefghijklmn".repeat(43)];
    for (i, input) in inputs.iter().enumerate() {
        for len in (0..=600).step_by(times(1, 298)) {
            t.test(&input[..len], &format!("input {i}, size {len}"));
        }
    }
}

/// The compressed data fits exactly, and one byte less is an error.
#[test]
fn tight_outputs() {
    let mut r = Random(6);
    for (level, c) in &mut Tester::new().0 {
        let mut inputs = vec![words(&mut r, times(5000, 600))];
        if !cfg!(miri) {
            inputs.extend([noise(&mut r, 5000), vec![7; 70_000], words(&mut r, 100_000)]);
        }
        for input in &inputs {
            let packed = c.compress_to_vec(Format::Raw, input);
            let mut tight = vec![0; packed.len()];
            assert_eq!(c.compress(Format::Raw, input, &mut tight), Ok(packed.len()), "level {level}");
            assert!(tight == packed);
            for less in (1..9).chain([packed.len() / 2, packed.len()]).step_by(times(1, 10)) {
                assert_eq!(
                    c.compress(Format::Raw, input, &mut tight[..packed.len() - less]),
                    Err(crate::CompressError::NoSpace)
                );
            }
        }
    }
}

/// Runs and other short periods, with sizes around those of windows, and a byte that breaks them
#[test]
fn periods() {
    let mut r = Random(7);
    let mut t = Tester::new();
    for period in (1..=20)
        .chain([31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 258, 259, 1000, 2047, 2048, 2049, 32767, 32768, 32769])
        .step_by(times(1, 14))
    {
        let unit = noise(&mut r, period);
        for size in &[WINDOW_SIZE, PLACES, 3 * PLACES][..times(3, 1)] {
            let size = size - 40 + r.below(80);
            let mut input: Vec<u8> = unit.iter().copied().cycle().take(size).collect();
            let what = format!("period {period}, size {size}");
            let packed = t.test(&input, &what);
            assert!(packed < size / 50 + 2 * period + 400 || period > WINDOW_SIZE, "{what}: {packed} bytes");
            for _ in 0..times(3, 0) {
                let at = r.below(size);
                input[at] ^= 1;
                t.test(&input, &what);
            }
        }
    }
}

/// Pages that are nearly the same as the one before. The tables only have a few positions of each long match, so behind a change, the
/// finder has to go on with the same offset.
#[test]
fn pages() {
    let (mut r, mut input) = (Random(9), Vec::new());
    let size = times(20_000, 4000);
    let mut page = noise(&mut r, size);
    let changes = times(20, 2) * 20;
    for _ in 0..changes / 20 {
        input.extend(&page);
        (0..20).for_each(|_| page[r.below(size)] = r.next() as u8);
    }
    let packed = Tester::new().test(&input, "pages");
    assert!(packed < page.len() + 12 * changes, "{packed} bytes");
}

/// One match in front of any border and behind it, and with the smallest and largest offsets
#[test]
fn borders() {
    let mut r = Random(8);
    let mut t = Tester::new();
    for round in 0..times(50, 1) {
        let mut input = noise(&mut r, times(140_000, 4000));
        let borders = [batches::FRONT, batches::FRONT + BATCH, WINDOW_SIZE, PLACES, 2 * PLACES, input.len()];
        for _ in 0..6 {
            let len = 3 + r.size(600);
            let at = (borders[r.below(borders.len())] + r.below(80)).saturating_sub(40 + r.below(2) * len);
            let at = at.clamp(1, input.len() - len);
            let offset =
                [1 + r.below(9), WINDOW_SIZE - r.below(9), WINDOW_SIZE + 1 + r.below(9), 1 + r.below(WINDOW_SIZE)];
            let offset = offset[r.below(4)].min(at);
            (at..at + len).for_each(|i| input[i] = input[i - offset]);
        }
        input.truncate(input.len() - r.below(100));
        t.test(&input, &format!("round {round}"));
    }
}

/// A match with the first bytes of the stream: in front of them, there is nothing, whatever is in front of the match.
#[test]
fn first_bytes() {
    let mut t = Tester::new();
    let rest = noise(&mut Random(10), times(5000, 200));
    for from in (0..20).step_by(times(1, 7)) {
        for before in [0, 1, b'x'] {
            let mut input: Vec<u8> = (1..=from).collect();
            input.extend(b"ABCDEFGHIJKL");
            input.extend(&rest[..100]);
            input.extend([before; 3]);
            input.extend(b"ABCDEFGHIJKL");
            input.extend(&rest);
            t.test(&input, &format!("{from} bytes in front of the first ones, and {before} in front of the others"));
        }
    }
}

/// Data that changes its kind, and matches that are found for sure
#[test]
fn mixed() {
    let mut r = Random(9);
    let mut t = Tester::new();
    for round in 0..times(40, 1) {
        let mut input = Vec::new();
        let mut what = String::new();
        while input.len() < times(200_000, 2000) {
            let size = r.size(times(60_000, 1000));
            let (name, part) = match r.below(5) {
                0 => ("noise", noise(&mut r, size)),
                1 => ("words", words(&mut r, size)),
                2 => ("run", vec![r.next() as u8; size]),
                3 => ("small", (0..size).map(|i| (i / 7) as u8).collect()),
                _ => ("again", input[r.below(input.len() + 1)..].iter().copied().take(size).collect()),
            };
            what += &format!(" {name} {size}");
            input.extend(part);
        }
        t.test(&input, &format!("round {round}:{what}"));
    }
    let text = words(&mut r, times(1 << 20, 2000));
    let packed = t.test(&text, "words");
    // In Miri, the text is so short that level 1 writes it with the static codes, which have 8 bits for each letter.
    assert!(packed < text.len() * times(4, 6) / 8, "{packed}");
    let twice = noise(&mut r, times(30_000, 1000)).repeat(5);
    let packed = t.test(&twice, "noise again and again");
    // DEFLATE needs 2 bytes for each 258 of such a match.
    assert!(packed < WINDOW_SIZE + 2000, "{packed}");
}
