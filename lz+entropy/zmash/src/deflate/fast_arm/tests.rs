use super::super::ALONE;
use super::super::Parts;
use super::super::bits::BitWriter;
use super::super::tests::{Random, check, old_positions};
use super::*;
use crate::mem::{Junk, spoil, zeroed};
use crate::{Compressor, Flush, Format, Status, StreamCompressor, compress_bound};
use std::format;
use std::vec::Vec;

const LEVELS: core::ops::RangeInclusive<u32> = ALONE + 1..=ALONE + 3;

impl FastArm {
    /// Puts junk into all that an earlier stream may have changed.
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        let FastArm { table, used, work, space } = self;
        let Work { slots, hits, rows, chosen } = work;
        spoil(slots, junk);
        spoil(hits, junk);
        spoil(rows, junk);
        spoil(chosen, junk);
        space.spoil(junk);
        old_positions(table, used, POSITION_BITS, ROUND, junk);
    }
}

struct All(Vec<Compressor>);

impl All {
    fn new() -> All {
        All(LEVELS.map(|level| Compressor::new(level).unwrap()).collect())
    }
    /// Compresses with all levels, checks the outputs, and returns the size of the largest one.
    fn round_trip(&mut self, input: &[u8], what: &str) -> usize {
        let bound = compress_bound(Format::Raw, input.len());
        let mut most = 0;
        for (c, level) in self.0.iter_mut().zip(LEVELS) {
            let mut out = std::vec![0xa5; bound];
            let what = format!("{what}, level {level}");
            let n = c.compress(Format::Raw, input, &mut out).unwrap_or_else(|_| panic!("{what}: over the limit"));
            check(&out[..n], input, &what);
            most = most.max(n);
        }
        most
    }
}

#[test]
fn small_sizes() {
    let mut c = All::new();
    let mut r = Random(3);
    let noise: Vec<u8> = (0..400).map(|_| r.next() as u8).collect();
    let words =
        b"the quick brown fox jumps over the lazy dog and the other quick fox jumps over the brown dog; ".repeat(5);
    for (i, data) in [&noise[..], &words[..400], &[0; 400], &b"abc".repeat(140)].iter().enumerate() {
        for n in 0..=400 {
            c.round_trip(&data[..n], &format!("kind {i}, {n} bytes"));
        }
    }
}

/// Matches of all lengths, at all kinds of offsets, around the borders of batches
#[test]
fn matches_at_borders() {
    let mut c = All::new();
    let mut r = Random(4);
    let noise: Vec<u8> = (0..70_000).map(|_| r.next() as u8).collect();
    for offset in [1, 2, 3, 7, 8, 9, 15, 16, 17, 255, 256, 4095, 4096, 4097, 32766, 32767, 32768] {
        for at in [BATCH - 6, 8 * BATCH - 3, 9 * BATCH - 1, 9 * BATCH, 9 * BATCH + 1, 16 * BATCH - 20] {
            let at = at.max(offset);
            for len in [1, 2, 3, 4, 5, 23, 24, 25, 100, 257, 258, 259, 260, 4000, 4096, 9000] {
                let mut input = noise.clone();
                input.resize(at + len + 40, 7);
                (at..at + len).for_each(|i| input[i] = input[i - offset]);
                let n = c.round_trip(&input, &format!("{len} bytes at {at}, offset {offset}"));
                if offset <= 32768 && len > 250 {
                    assert!(
                        n + len < input.len() + 150 + len / 30,
                        "{len} bytes at {at}, offset {offset} not found: {n}"
                    );
                }
            }
        }
    }
}

/// Zeros, or a few bytes again and again, for longer than positions have bits
#[test]
fn long_runs() {
    let mut c = All::new();
    for period in [1, 2, 3, 5, 100, 4096, 5000, 32767, 32768, 40_000] {
        for size in [65_535, 65_536, 65_537, 200_000, 1_000_000] {
            let mut r = Random(period as u64 + 1);
            let input: Vec<u8> = (0..period).map(|_| r.next() as u8).collect::<Vec<_>>().repeat(size / period + 1);
            let n = c.round_trip(&input[..size], &format!("period {period}, {size} bytes"));
            if period <= 32768 {
                assert!(n < period + size / 90 + 200, "period {period}, {size} bytes: {n}");
            }
        }
    }
}

/// A mix of noise, words and runs, and copies of earlier parts with single bytes changed
fn random_input(seed: u64) -> Vec<u8> {
    let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    for _ in 0..4 {
        r.next();
    }
    let size = r.size(300_000);
    let (longest, alphabet, noise) = (r.size(20_000) + 1, r.size(255) + 1, r.below(100));
    let mut v = Vec::new();
    while v.len() < size {
        let n = r.size(longest);
        if v.is_empty() || r.below(100) < noise {
            (0..n).for_each(|_| v.push(r.below(alphabet) as u8));
        } else {
            let offset = r.size(v.len().min(70_000)).max(1);
            (0..n).for_each(|_| v.push(v[v.len() - offset]));
            if r.below(2) == 0 {
                let last = v.len() - 1;
                v[last] ^= 1;
            }
        }
    }
    v.truncate(size);
    v
}

#[test]
fn random_inputs() {
    let seeds = std::env::var("SEEDS").map_or(300, |s| s.parse().unwrap());
    let mut c = All::new();
    for seed in 1..=seeds {
        let input = random_input(seed);
        c.round_trip(&input, &format!("seed {seed}"));
        // The output doesn't depend on what was compressed before, or on the room, and one byte less is an error.
        let (i, level) = (seed as usize % c.0.len(), LEVELS.start() + seed as u32 % c.0.len() as u32);
        let expected = c.0[i].compress_to_vec(Format::Raw, &input);
        let mut tight = std::vec![0; expected.len()];
        assert!(Compressor::new(level).unwrap().compress(Format::Raw, &input, &mut tight).is_ok(), "seed {seed}");
        assert!(tight == expected, "seed {seed}");
        assert!(c.0[i].compress(Format::Raw, &input, &mut tight[..expected.len() - 1]).is_err(), "seed {seed}");
    }
}

/// The bytes of a preset dictionary only go into the table, and what follows refers to them.
#[test]
fn dictionary() {
    let mut r = Random(6);
    let noise: Vec<u8> = (0..32_768).map(|_| r.next() as u8).collect();
    for level in LEVELS {
        let mut c = StreamCompressor::new(level, Format::Raw).unwrap();
        for size in [100, 5000, BATCH, BATCH + 1, 32_767, 32_768] {
            let (dictionary, mut output) = (&noise[..size], std::vec![0; 40_000]);
            c.reset_with_dictionary(Format::Raw, dictionary);
            let done = c.compress(dictionary, &mut output, Flush::Finish).unwrap();
            assert!(done.status == Status::Done && done.written < 50 + size / 90, "level {level}, {size} bytes");
            // For a decoder, the dictionary is in a stored block in front of the stream.
            let mut all = std::vec![0];
            all.extend((size as u32 | !(size as u32) << 16).to_le_bytes());
            all.extend(dictionary);
            all.extend(&output[..done.written]);
            check(&all, &dictionary.repeat(2), &format!("level {level}, {size} bytes"));
        }
    }
}

/// The fast passes do the same as the plain ones.
#[test]
fn like_plain() {
    let seeds = std::env::var("SEEDS").map_or(300, |s| s.parse().unwrap());
    let (mut fast, mut slow) = (zeroed::<FastArm>().unwrap(), zeroed::<FastArm>().unwrap());
    let (mut space, mut other) = (zeroed::<Space>().unwrap(), zeroed::<Found>().unwrap());
    let mut scratch = Parts::new();
    for seed in 1..=seeds {
        let input = random_input(seed);
        let step = seed as usize % 3 + 1;
        fast.table.fill(0);
        slow.table.fill(0);
        let mut output = std::vec![0; compress_bound(Format::Raw, input.len())];
        let mut r = Random(seed);
        let mut passes = |b: &Batch, found: &mut Found, _: &mut Stream| {
            // Some batches are looked up with other strings, whatever they are.
            let strings = [b.strings, b.strings, batches::THREE, batches::EVERY_OTHER][r.below(4)];
            let b = &Batch { strings, step: if strings == 0 { b.step } else { 1 }, ..*b };
            let step = b.step as usize;
            let what = format!(
                "seed {seed}, batch at {} of {}, step {step}, strings {strings:x}",
                b.base.wrapping_add(b.from),
                input.len()
            );
            let to = b.limit.min(b.from + BATCH);
            let base = (WINDOW_SIZE + 1).wrapping_add(b.base) as u32;
            let count = find(step, b, base, to, &mut fast.table, &mut fast.work);
            let all = plain::find(step, b, base, to, &mut slow.table, &mut slow.work.hits);
            assert_eq!(count, all, "{what}");
            assert!(fast.table == slow.table, "{what}");
            assert_eq!(fast.work.hits.here[..count], slow.work.hits.here[..count], "{what}");
            assert_eq!(fast.work.hits.there[..count], slow.work.hits.there[..count], "{what}");
            if count == 0 {
                return to;
            }
            compare(b, count, &mut fast.work.hits);
            plain::compare(b.window, step, count, &mut slow.work.hits);
            let n = fill(count, &mut fast.work.hits);
            assert_eq!(fast.work.hits.reach[..count], slow.work.hits.reach[..count], "{what}");
            choose(b, n, &mut fast.work);
            plain::choose(&fast.work.hits, step, b.cost as u8, n, &mut slow.work.rows);
            for (row, (a, b)) in fast.work.rows.both[..n].iter().zip(&slow.work.rows.both[..n]).enumerate() {
                assert_eq!(a[0], b[0], "{what}, row {row}");
                for lane in (0..LANES).filter(|&lane| a[0][lane] != 0) {
                    assert_eq!(a[1][lane], b[1][lane], "{what}, row {row}, lane {lane}");
                }
            }
            trace(n, &mut fast.work);
            plain::trace(n, &mut slow.work.rows);
            assert!(fast.work.rows.taken[..n / 8] == slow.work.rows.taken[..n / 8], "{what}");
            let last = found.count;
            other.count = last;
            other.parts::<ROOM>()[1][last] = found.parts::<ROOM>()[1][last];
            collect(b, to, n, count, &mut fast.work, found);
            plain::collect(b, to, &fast.work.hits, n, &slow.work.rows, &mut other);
            let matches = |f: &super::super::block::Matches| (last + 1..=f.count).map(|i| f.get(i)).collect::<Vec<_>>();
            assert_eq!(matches(found), matches(&*other), "{what}");
            to
        };
        let mut out = BitWriter::new(&mut output);
        let mut stream = Stream::new(&input, &mut out, &mut scratch);
        batches::compress(step, &mut stream, &mut space, &mut passes).unwrap();
        let n = stream.out.bits().bytes();
        check(&output[..n], &input, &format!("seed {seed}"));
    }
}

/// Positions in the table start again after 4 MB.
#[test]
#[cfg_attr(miri, ignore)]
fn large_input() {
    let mut r = Random(5);
    let words: Vec<Vec<u8>> =
        (0..3000).map(|_| (0..2 + r.below(9)).map(|_| b'a' + r.below(26) as u8).collect()).collect();
    let mut input = Vec::new();
    while input.len() < 9 << 20 {
        input.extend(&words[r.below(words.len())]);
        input.push(b' ');
    }
    let mut c = All::new();
    let part = c.round_trip(&input[..3 << 20], "3 MB");
    let all = c.round_trip(&input, "9 MB");
    assert!(all < part * 3 + part / 20, "{part} {all}");
}
