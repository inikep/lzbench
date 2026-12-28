//! Tests of the fast levels: whole outputs, and each pass beside the plain one
use super::super::Parts;
use super::super::batches::REACH;
use super::super::bits::BitWriter;
use super::super::block::HISTORY;
use super::super::tests::{Random, check, mixed_input, old_positions, random_case};
use super::super::{ALONE, Compressor, compress_bound};
use super::*;
use crate::Format;
use crate::mem::{Junk, spoil, zeroed};
use alloc::vec;
use alloc::vec::Vec;
use std::format;
use std::string::String;

const LEVELS: core::ops::RangeInclusive<u32> = ALONE + 1..=ALONE + 3;

struct Tester(Vec<(u32, Compressor)>);

impl Tester {
    fn new() -> Option<Tester> {
        Avx2::get()?;
        // The levels only differ in a number.
        Some(Tester(LEVELS.take(times(3, 1)).map(|level| (level, Compressor::new(level).unwrap())).collect()))
    }

    /// Compresses the input with all levels, checks the outputs, and returns the size of the largest one.
    fn test(&mut self, input: &[u8], what: &str) -> usize {
        let mut largest = 0;
        for (level, c) in &mut self.0 {
            let what = format!("level {level}, {what}");
            let bound = compress_bound(Format::Raw, input.len());
            let mut out = vec![0xa5; bound + 100];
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

impl FastAvx2 {
    /// Puts junk into all that an earlier stream may have changed.
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        let FastAvx2 { table, used, lists, space } = self;
        spoil(lists, junk);
        space.spoil(junk);
        lists.start[..AHEAD].fill(0);
        old_positions(table, used, POSITION_BITS, ROUND, junk);
    }
}

/// How often to do something, and how often in Miri
fn times(all: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { all }
}

fn seeds() -> u64 {
    std::env::var("SEEDS").map_or(times(300, 4) as u64, |s| s.parse().unwrap())
}

/// The fast passes do the same as the plain ones.
#[test]
fn like_plain() {
    let Some(cpu) = Avx2::get() else { return };
    let (mut fast, mut slow) = (zeroed::<FastAvx2>().unwrap(), zeroed::<FastAvx2>().unwrap());
    let (mut space, mut other) = (zeroed::<Space>().unwrap(), zeroed::<Found>().unwrap());
    let mut scratch = Parts::new();
    for seed in 1..=seeds() {
        let input = match seed % 9 {
            // Matches as far away as possible, and a bit farther
            0 => noise(&mut Random(seed), WINDOW_SIZE - 1 + seed as usize / 9 % 3).repeat(3),
            1..5 => random_case(seed).input,
            _ => mixed_input(seed),
        };
        let step = seed as usize / 5 % 3 + 1;
        fast.table.fill(0);
        slow.table.fill(0);
        fast.lists.long = seed % 4 == 0;
        let mut output = vec![0; compress_bound(Format::Raw, input.len())];
        let mut r = Random(seed);
        let mut passes = |b: &Batch, found: &mut Found, _: &mut Stream| {
            // Some batches are looked up with other strings, whatever they are.
            let strings = [b.strings, b.strings, batches::THREE, batches::EVERY_OTHER][r.below(4)];
            let b = &Batch { strings, step: if strings == 0 { b.step } else { 1 }, ..*b };
            let what =
                format!("seed {seed}, step {}, batch at {} of {}", step, b.base.wrapping_add(b.from), input.len());
            avx2::compare_with_plain(
                cpu,
                b,
                (WINDOW_SIZE + 1).wrapping_add(b.base) as u32,
                (&mut fast.table, &mut fast.lists, found),
                (&mut slow.table, &mut slow.lists, &mut other),
                &what,
            )
        };
        let mut out = BitWriter::new(&mut output);
        let mut stream = Stream::new(&input, &mut out, &mut scratch);
        batches::compress(step, &mut stream, &mut space, &mut passes).unwrap();
        let n = stream.finish();
        check(&output[..n], &input, &format!("seed {seed}"));
    }
}

#[test]
fn random_inputs() {
    let Some(mut t) = Tester::new() else { return };
    for seed in 1..=seeds() {
        let input = random_case(seed).input;
        t.test(&input, &format!("seed {seed}"));
        // The output doesn't depend on what was compressed before.
        let i = seed as usize % t.0.len();
        let (level, used) = &mut t.0[i];
        let expected = used.compress_to_vec(Format::Raw, &input);
        assert!(Compressor::new(*level).unwrap().compress_to_vec(Format::Raw, &input) == expected, "seed {seed}");
    }
}

#[test]
fn small_sizes() {
    let Some(mut t) = Tester::new() else { return };
    let mut r = Random(5);
    let inputs =
        [noise(&mut r, 600), words(&mut r, 600), vec![0; 600], b"abc".repeat(200), b"abcdefghijklmn".repeat(43)];
    for (i, input) in inputs.iter().enumerate() {
        for len in (0..=600).step_by(times(1, 149)) {
            t.test(&input[..len], &format!("input {i}, size {len}"));
        }
    }
}

/// The compressed data fits exactly, and one byte less is an error.
#[test]
fn tight_outputs() {
    let Some(mut t) = Tester::new() else { return };
    let mut r = Random(6);
    for (level, c) in &mut t.0 {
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

/// Runs and other short periods, with sizes around those of batches and windows, and a byte that breaks them
#[test]
fn periods() {
    let Some(mut t) = Tester::new() else { return };
    let mut r = Random(7);
    for period in (1..=20)
        .chain([31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 258, 259, 1000, 2047, 2048, 2049, 32766, 32767, 32768])
        .step_by(times(1, 14))
    {
        let unit = noise(&mut r, period);
        for size in &[BATCH, REACH, 3 * REACH][..times(3, 1)] {
            let size = size - 40 + r.below(80);
            let mut input: Vec<u8> = unit.iter().copied().cycle().take(size).collect();
            let what = format!("period {period}, size {size}");
            let packed = t.test(&input, &what);
            assert!(packed < size / 50 + 2 * period + 400, "{what}: {packed} bytes");
            for _ in 0..times(3, 0) {
                let at = r.below(size);
                input[at] ^= 1;
                t.test(&input, &what);
            }
        }
    }
}

/// One match in front of any border and behind it, and with the smallest and largest offsets
#[test]
fn borders() {
    let Some(mut t) = Tester::new() else { return };
    let mut r = Random(8);
    for round in 0..times(300, 1) {
        let mut input = noise(&mut r, times(140_000, BATCH + 1000));
        let borders = [BATCH, HISTORY, REACH, REACH + BATCH, 2 * REACH, input.len()];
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

/// Data that changes its kind, and matches that are found for sure
#[test]
fn mixed() {
    let Some(mut t) = Tester::new() else { return };
    let mut r = Random(9);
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
    assert!(packed < text.len() * times(3, 4) / 5, "{packed}");
    let twice = noise(&mut r, times(30_000, 1000)).repeat(5);
    let packed = t.test(&twice, "noise again and again");
    assert!(packed < 32_000, "{packed}"); // DEFLATE needs 2 bytes for each 258 of such a match
}

/// Positions in the table have to start again after a few inputs, and a large input has more than they can count.
#[test]
#[cfg_attr(miri, ignore)]
fn many_positions() {
    let Some(mut t) = Tester::new() else { return };
    let mut r = Random(10);
    let input = words(&mut r, 9 << 20);
    let part = t.test(&input[..3 << 20], "3 MB");
    let all = t.test(&input, "9 MB");
    assert!(all < part * 3 + part / 20, "{part} {all}");
    for round in 0..20 {
        let size = r.below(1 << 20);
        t.test(&input[..size], &format!("round {round}, {size} bytes"));
    }
}
