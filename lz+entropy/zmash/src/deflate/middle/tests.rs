//! Each stage against simple code for the same, for all kinds of CPUs
use super::super::tests::Random;
use super::super::tokens::{LENGTHS, OFFSETS};
use super::super::{ALONE, BitWriter, PASSES, Parts};
use super::find::*;
use super::simd::*;
use super::*;
use crate::mem::{Junk, is_zero, spoil, zeroed};
use crate::{Compressor, Decompressor, Flush, Format, StreamCompressor};
use std::format;
use std::vec;
use std::vec::Vec;

impl Middle {
    /// Puts junk into all that an earlier stream may have changed. The last position of a whole chunk gets compared with the
    /// entry behind it, where there always is a 0. Long matches are taken out again of where they become possible.
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        assert!(is_zero(&self.found.offset[CHUNK..]) && is_zero(self.path.long.as_flattened().as_flattened()));
        spoil(self, junk);
        self.found.offset[CHUNK..].fill(0);
        self.path.long.as_flattened_mut().as_flattened_mut().fill(0);
    }
}

/// The middle levels and the one above them. In Miri, one of them has to be enough.
fn levels() -> core::ops::RangeInclusive<u32> {
    ALONE + 4..=if cfg!(miri) { ALONE + 4 } else { ALONE + PASSES }
}

/// Runs `f` with what this CPU can do, and with loops. In Miri, it can do nothing in one round, and more in another one.
fn for_all_cpus(mut f: impl FnMut(Cpu)) {
    Cpu::get().into_iter().chain([Cpu::Loops]).take(if cfg!(miri) { 1 } else { 2 }).for_each(&mut f);
}

/// Bytes with many matches of all lengths, and some far apart
fn some_input(r: &mut Random, len: usize) -> Vec<u8> {
    let mut v: Vec<u8> = Vec::new();
    let kinds = 1 + r.below(200);
    while v.len() < len {
        let most = if r.below(20) == 0 { 5000 } else { 40 };
        let n = 1 + r.size(most);
        if v.is_empty() || r.below(3) == 0 {
            v.extend((0..n.min(30)).map(|_| r.below(kinds) as u8));
        } else {
            let offset = 1 + r.size(v.len().min(40_000)).min(v.len() - 1);
            (0..n).for_each(|_| v.push(v[v.len() - offset]));
        }
    }
    v.truncate(len);
    v
}

fn lens(r: &mut Random) -> usize {
    match r.below(4) {
        0 => 1 + r.below(300),
        1 => 1 + r.below(9000),
        2 => 1 + r.below(70_000),
        _ => 60_000 + r.below(100_000),
    }
}

/// Whatever the last block was like
fn some_prices(r: &mut Random) -> Box<Prices> {
    let (most, average) = (1 + r.below(15), r.below(10));
    let mut len = |_| r.below(most + 1) as u8;
    let (litlen, offset) = (core::array::from_fn(&mut len), core::array::from_fn(&mut len));
    let mut prices = zeroed::<Prices>().unwrap();
    prices.set(&Lengths { litlen, offset }, average as u32);
    prices
}

/// Cuts an input into segments and those into chunks, whose sizes the function returns.
fn for_all_chunks(seed: u64, input: &[u8], mut f: impl FnMut(&Segment, usize) -> usize) {
    let mut r = Random::new(seed);
    let (mut from, mut end) = (find::FRONT, find::FRONT);
    while from < input.len() {
        if from == end {
            end = if r.below(3) == 0 { from + 1 + r.below(input.len() - from) } else { input.len() };
        }
        from += f(&Segment::whole(&input[..end]), from);
    }
}

fn some_effort(r: &mut Random) -> &'static Effort {
    &LEVELS[r.below(LEVELS.len())]
}

/// Parts of the input that are the same as those before them for long, which aren't searched
#[test]
fn long_repeats() {
    let sizes = if cfg!(miri) { 1 } else { 60 };
    let mut c: Vec<Compressor> = levels().map(|level| Compressor::new(level).unwrap()).collect();
    for seed in 0..sizes {
        let mut r = Random::new(seed);
        let mut input = some_input(&mut r, 1 + seed as usize * 100);
        for _ in 0..if cfg!(miri) { 1 } else { 1 + r.below(6) } {
            let offset = 1 + r.size(40_000).min(input.len() - 1);
            let size = if cfg!(miri) { 9000 } else { 500 + r.size(150_000) };
            (0..size).for_each(|_| input.push(input[input.len() - offset]));
            let n = r.size(3000);
            input.extend(some_input(&mut r, n));
        }
        for c in &mut c {
            let packed = c.compress_to_vec(Format::Raw, &input);
            let mut out = vec![0; input.len()];
            Decompressor::new().decompress(Format::Raw, &packed, &mut out).unwrap();
            assert!(out == input, "seed {seed}");
        }
    }
    if !cfg!(miri) {
        let packed = c[0].compress_to_vec(Format::Raw, &vec![0; 1 << 20]).len();
        assert!(packed < 1200, "{packed}");
    }
}

/// Streams with flushes at any place, by a compressor that was used before and by a new one. What comes after a full flush can
/// be read without anything in front of it.
#[test]
fn streams_in_pieces() {
    for level in levels() {
        let mut used = StreamCompressor::new(level, Format::Raw).unwrap();
        for seed in 0..if cfg!(miri) { 1 } else { 25 } {
            let mut r = Random::new(seed * 10 + level as u64);
            let len = if cfg!(miri) { 700 } else { [900, 9000, 90_000, 300_000][r.below(4)] };
            // Long matches are what is special here.
            let mut input = some_input(&mut r, len / 10 + 1);
            while input.len() < len {
                let offset = 1 + r.size(input.len().min(40_000)).min(input.len() - 1);
                (0..300 + r.below(1000)).for_each(|_| input.push(input[input.len() - offset]));
                input.push(r.next() as u8);
            }
            input.truncate(len);
            let most = 1 + r.size(len);
            let mut pieces = vec![];
            let mut end = 0;
            while end < len && pieces.len() < if cfg!(miri) { 3 } else { 100 } {
                end = len.min(end + r.size(most));
                pieces.push((end, [Flush::None, Flush::Sync, Flush::Full][r.below(3)]));
            }
            pieces.push((len, Flush::Finish));
            let mut alone = vec![(0, 0)];
            let mut pack = |c: &mut StreamCompressor| {
                c.reset(Format::Raw);
                let (mut out, mut from) = (vec![], 0);
                for &(end, flush) in &pieces {
                    let mut piece = &input[from..end];
                    while let Some(chunk) = c.next_chunk(&mut piece, flush).unwrap() {
                        out.extend_from_slice(chunk);
                    }
                    if flush == Flush::Full {
                        alone.push((end, out.len()));
                    }
                    from = end;
                }
                out
            };
            let packed = pack(&mut used);
            assert!(packed == pack(&mut StreamCompressor::new(level, Format::Raw).unwrap()), "level {level}, {seed}");
            for (at, packed_at) in alone {
                let mut back = vec![0; len - at];
                let done = Decompressor::new().decompress(Format::Raw, &packed[packed_at..], &mut back);
                let done = done.unwrap_or_else(|e| panic!("level {level}, {seed} from {at}: {e:?}"));
                assert_eq!((done.read, done.written), (packed.len() - packed_at, len - at), "level {level}, {seed}");
                assert!(back == input[at..], "level {level}, {seed} from {at}");
            }
        }
    }
}

/// Long matches that end close to the end of a chunk, or of a segment in it
#[test]
fn matches_end_at_chunks() {
    let mut r = Random::new(5);
    let noise: Vec<u8> = (0..20_000).map(|_| r.next() as u8).collect();
    // Only the levels in the middle have chunks. The others are here for their own sake, but in Miri, all together take too long.
    for level in levels().filter(|&level| !cfg!(miri) || level == 8) {
        let mut c = Compressor::new(level).unwrap();
        // The first chunk begins behind the first bytes of the stream.
        for end in [find::FRONT + CHUNK - ROWS, find::FRONT + CHUNK] {
            for to in (end - 20..end + 5).step_by(if cfg!(miri) { 25 } else { 1 }) {
                let mut input = noise[..4000].to_vec();
                (4000..to).for_each(|i| input.push(input[i - 4000]));
                input.push(!input[to - 4000]);
                input.extend(&noise[to..][..if cfg!(miri) { 300 } else { 10_000 }]);
                let packed = c.compress_to_vec(Format::Raw, &input);
                let mut back = vec![0; input.len()];
                let done = Decompressor::new().decompress(Format::Raw, &packed, &mut back).unwrap();
                assert_eq!((done.read, done.written), (packed.len(), input.len()), "level {level}, up to {to}");
                assert!(back == input, "level {level}, up to {to}");
            }
        }
    }
}

/// The level above these takes no match that goes on behind the end of a region. Until the next one comes, strings go on with zeros there,
/// which may be right.
#[test]
#[cfg_attr(miri, ignore)]
fn matches_end_with_a_region() {
    let mut r = Random::new(5);
    let mut c = Compressor::new(ALONE + PASSES).unwrap();
    for n in 1..20 {
        let mut input: Vec<u8> = (0..rows::REGION + 1000).map(|_| r.next() as u8).collect();
        input[rows::REGION..][..300].fill(0);
        input.copy_within(rows::REGION - n..rows::REGION + 300, rows::REGION - 5000);
        let packed = c.compress_to_vec(Format::Raw, &input);
        let mut back = vec![0; input.len()];
        let done = Decompressor::new().decompress(Format::Raw, &packed, &mut back).unwrap();
        assert_eq!((done.read, done.written), (packed.len(), input.len()), "{n} bytes in front of the end");
        assert!(back == input, "{n} bytes in front of the end");
    }
}

/// A stream of the level above these gets larger tables once it has enough bytes. Then everything before has to get into them, so what
/// comes again behind this place only needs a few matches.
#[test]
#[cfg_attr(miri, ignore)]
fn tables_get_larger() {
    let mut r = Random::new(5);
    let noise: Vec<u8> = (0..200_000).map(|_| r.next() as u8).collect();
    let mut used = StreamCompressor::new(ALONE + PASSES, Format::Raw).unwrap();
    for n in 0..60 {
        let dictionary = [0, 1, 300, 10_000, 40_000][n % 5];
        let first = [1, LARGE - 5000, LARGE - 1, LARGE][n % 4] + n / 4 % 2;
        let second = [1, 5000, if n < 6 { 140_000 } else { 30_000 }][n % 3];
        let flush = [Flush::None, Flush::Sync, Flush::Full][n / 3 % 3];
        let new = dictionary + first + second;
        let again = new.min(20_000);
        let mut input = noise[..new].to_vec();
        input.extend_from_within(new - again..);
        let pack = |c: &mut StreamCompressor| {
            c.reset_with_dictionary(Format::Raw, &input[..dictionary]);
            let (mut out, mut from) = (vec![], dictionary);
            for (end, flush) in [(dictionary + first, flush), (new, flush), (input.len(), Flush::Finish)] {
                let mut piece = &input[from..end];
                while let Some(chunk) = c.next_chunk(&mut piece, flush).unwrap() {
                    out.extend_from_slice(chunk);
                }
                from = end;
            }
            out
        };
        let packed = pack(&mut used);
        assert!(packed == pack(&mut StreamCompressor::new(ALONE + PASSES, Format::Raw).unwrap()), "stream {n}");
        if flush != Flush::Full {
            assert!(packed.len() < first + second + 500, "stream {n}: {} bytes for {first} + {second}", packed.len());
        }
        // For the decoder, the dictionary is a stored block in front.
        let len = dictionary as u16;
        let mut all = [&[0][..], &len.to_le_bytes(), &(!len).to_le_bytes(), &input[..dictionary]].concat();
        all.extend(&packed);
        let mut back = vec![0; input.len()];
        let done = Decompressor::new().decompress(Format::Raw, &all, &mut back).unwrap();
        assert_eq!((done.read, done.written), (all.len(), input.len()), "stream {n}");
        assert!(back == input, "stream {n}");
    }
}

/// Matches with all 258 bytes get short codes, also if the last group of a region has only one or two of them: the first pass has to see
/// them, too.
#[test]
#[cfg_attr(miri, ignore)]
fn runs_of_one_byte() {
    let mut c = Compressor::new(ALONE + PASSES).unwrap();
    for groups in [0, 1, 2, 5, 12] {
        for rest in (260..520).step_by(11) {
            let n = groups * ways::GROUP + rest;
            let packed = c.compress_to_vec(Format::Raw, &vec![7; n]).len();
            assert!(packed < 25 + n / 1000, "{packed} bytes for {n}");
        }
    }
}

/// A match goes back to the beginning of the stream at most, even if the window still has the same bytes in front of that, from
/// another stream. Steps for them would be missing for other matches of the chunk.
#[test]
#[cfg_attr(miri, ignore)] // There's nothing in here that other tests don't have, except for the output.
fn matches_begin_in_the_stream() {
    let mut r = Random::new(5);
    let noise: Vec<u8> = (0..32 * long::STEPS + 500).map(|_| r.next() as u8).collect();
    let mut input = [&noise, &noise[..100]].concat();
    while input.len() < 8000 {
        input.extend(&noise[100 + r.below(4000)..][..200]);
        input.push(r.next() as u8);
    }
    // It ends where the window does, with what is in front of the second copy of the beginning.
    let mut other: Vec<u8> = (0..WINDOW).map(|_| r.next() as u8).collect();
    other[WINDOW - noise.len()..].copy_from_slice(&noise);
    for level in levels() {
        let mut c = Compressor::new(level).unwrap();
        let packed = c.compress_to_vec(Format::Raw, &input);
        c.compress_to_vec(Format::Raw, &other);
        assert!(c.compress_to_vec(Format::Raw, &input) == packed, "level {level}: another stream makes a difference");
    }
}

/// The last chunk in front of the window's end may have any size.
#[test]
fn chunks_fit_into_the_window() {
    let mut found = zeroed::<Found>().unwrap();
    let input = vec![7; WINDOW + CHUNK];
    found.start(&LEVELS[1][3], input.len());
    for_all_cpus(|cpu| {
        for rest in (1..=2 * PIECE).step_by(if cfg!(miri) { 2 * PIECE } else { 1 }) {
            let chunk = Chunk::new(WINDOW - rest, WINDOW - rest, CHUNK + rest);
            assert_eq!(chunk.size, rest);
            found.chunk(cpu, &LEVELS[1][2], &input, &chunk, 0);
        }
    });
}

/// What the finder says about each position is true.
#[test]
fn candidates_are_matches() {
    let mut found = zeroed::<Found>().unwrap();
    let rounds = if cfg!(miri) { 1 } else { 60 };
    for seed in 0..rounds {
        let mut r = Random::new(seed);
        let len = if cfg!(miri) { 900 } else { lens(&mut r) };
        let (input, effort) = (some_input(&mut r, len), some_effort(&mut r));
        for_all_cpus(|cpu| {
            for_all_chunks(seed, &input, |segment, from| {
                if from == find::FRONT {
                    found.start(&effort[3], len);
                }
                let input = segment.input;
                let chunk = Chunk::new(from, segment.base + from, input.len() - from);
                found.chunk(cpu, &effort[from % 3], input, &chunk, 0);
                for i in 0..chunk.end() {
                    let at = chunk.from + i;
                    let (offset, bytes, front) = (found.offset[i], found.len[i], found.front[i]);
                    // What is behind the end is cut off later.
                    let same = |k: isize| {
                        let k = at as isize + k;
                        let copy = k - offset as isize - 1;
                        k as usize >= input.len() || copy >= 0 && input[k as usize] == input[copy as usize]
                    };
                    let place = format!("{at} of {len}, offset {offset} + 1, {seed}");
                    assert!((0..bytes as isize).all(same), "{place}, length {bytes}");
                    let wrong = (0..8).find(|&k| front >> k & 1 != 0 && !same(k as isize - 8));
                    assert!(wrong.is_none(), "{place}, front {front:08b}");
                    assert!(front == 0 || bytes >= 3);
                }
                chunk.size
            });
        });
    }
}

/// Every step that the path takes, from any position, is a match.
#[test]
fn steps_are_matches() {
    let mut middle = zeroed::<Middle>().unwrap();
    let rounds = if cfg!(miri) { 1 } else { 20 };
    for seed in 0..rounds {
        let mut r = Random::new(seed);
        let len = if cfg!(miri) { 900 } else { lens(&mut r) };
        let (input, effort) = (some_input(&mut r, len), some_effort(&mut r));
        for_all_cpus(|cpu| {
            let mut r = Random::new(seed);
            for_all_chunks(seed, &input, |segment, from| {
                if from == find::FRONT {
                    middle.found.start(&effort[3], len);
                }
                let input = segment.input;
                let chunk = Chunk::new(from, segment.base + from, input.len() - from);
                middle.chunk = chunk;
                middle.found.chunk(cpu, &effort[from % 3], input, &chunk, 0);
                middle.prices = *some_prices(&mut r);
                long::find(cpu, &mut middle, input.len() - from);
                price::price(cpu, &mut middle);
                path::find(cpu, &mut middle);
                let Middle { found, longs, path, .. } = &*middle;
                for i in 0..chunk.size {
                    let (end, offset) = path.step(found, longs, i);
                    let place = format!("{from} + {i} to {end}, offset {offset} + 1, of {len}, {seed}");
                    assert!(end == i + 1 || end >= i + 3, "{place}");
                    let end = end.min(input.len() - from);
                    assert!(end == i + 1 || found.is_match(chunk.position, i, end, offset), "{place}");
                }
                chunk.size
            });
        });
    }
}

/// The level above these knows nearly all nearest matches, whichever lengths have tables. In inputs of a single group, its way is the
/// cheapest one.
#[test]
fn passes_find_the_cheapest_way() {
    let (mut work, mut memory) = (Passes::new().unwrap(), Parts::new());
    let (mut all, mut missing, mut wrong) = (0, 0, 0);
    for seed in 0..if cfg!(miri) { 1 } else { 60 } {
        let mut r = Random::new(seed);
        let len = match seed % 8 {
            _ if cfg!(miri) => 300,
            6 => 2201 + r.below(1896),
            7 => 16_384 + r.below(16_384),
            _ => r.size(4096).max(1),
        };
        let mut input = some_input(&mut r, len);
        input.truncate(len);
        // In some of them, the last bytes come nowhere else, and are behind what the first pass sees. So each costs 15 bits. Then nothing
        // is cheaper, also not what is left in memory of a match with offset 1.
        let new = seed % 8 == 6 && len > 2200;
        if new {
            input[len - 50..].iter_mut().zip(200..).for_each(|(byte, new)| *byte = new);
        }
        // Strings go on with zeros behind the end.
        let bytes = [&input[..], &[0; 32]].concat();
        for_all_cpus(|cpu| {
            let (mut out, junk) = (vec![0; 2 * len + 100], if new { 0 } else { r.next() });
            work.spoil(&mut |bytes| bytes.fill(junk as u8));
            let mut writer = BitWriter::new(&mut out);
            passes(cpu, &mut work, &mut Stream::new(&input, &mut writer, &mut memory)).unwrap();
            // The nearest match of each length, or 0 for those that go on behind the end, too. If two strings have the same hash value, it
            // isn't one.
            let mut near = vec![[0; 17]; len];
            let wrong_before = wrong;
            for n in MIN_MATCH..=16 {
                let mut last = std::collections::HashMap::new();
                for at in 0..len {
                    let by = last.insert(&bytes[at..at + n], at).map_or(0, |before| at - before);
                    let found = work.rows.near[n - 1][WINDOW_SIZE + at] as usize + 1;
                    let found = if found > at { 0 } else { found };
                    let is_match = bytes[at - found..][..n] == bytes[at..][..n];
                    all += 1;
                    missing += (is_match && found != by) as usize;
                    wrong += !is_match as usize;
                    near[at][n] = if at + n > len { 0 } else { found };
                }
            }
            if len > 4096 {
                return;
            }
            // Longer matches make it cheaper, so then this is only the most that it can cost.
            let price = |symbol: usize| work.prices[symbol] as i32;
            let mut costs = vec![0; len + 1];
            let mut any_long = false;
            #[allow(clippy::needless_range_loop)]
            for at in (0..len).rev() {
                costs[at] = costs[at + 1] + price(input[at] as usize);
                for n in MIN_MATCH..=16 {
                    if near[at][n] != 0 {
                        let symbols = price(LENGTHS + length_slot(n - 3).0)
                            + price(OFFSETS + offset_symbol(near[at][n] as u32 - 1));
                        costs[at] = costs[at].min(costs[at + n] + symbols);
                    }
                }
                any_long |= work.rows.long[at] > 16;
                let cost = (work.costs[at].wrapping_sub(work.costs[len]) as i16 >> 4) as i32;
                let fine = cost == costs[at] || any_long && cost < costs[at] || wrong > wrong_before;
                assert!(fine, "{cost} instead of {} at {at} of {len}, seed {seed}", costs[at]);
            }
        });
    }
    std::println!("{missing} of {all} matches are missing, and {wrong} are wrong");
    assert!(missing <= all / 50 && wrong <= all / 10_000);
}

/// The same with loops as with vectors, for several regions
#[test]
#[cfg_attr(miri, ignore)]
fn passes_with_loops() {
    let (mut work, mut memory) = (Passes::new().unwrap(), Parts::new());
    for seed in 0..6 {
        let mut r = Random::new(seed);
        let len = 300_000 + r.below(100_000);
        let input = some_input(&mut r, len);
        let mut before = None;
        for_all_cpus(|cpu| {
            let mut out = vec![0; input.len() + input.len() / 8 + 100];
            let mut writer = BitWriter::new(&mut out);
            let mut stream = Stream::new(&input, &mut writer, &mut memory);
            passes(cpu, &mut work, &mut stream).unwrap();
            let now = (stream.long, crate::crc32(0, &out));
            assert!(before.is_none_or(|before| before == now), "seed {seed}");
            before = Some(now);
        });
    }
}

/// An operation with two registers
type Two<S> = fn(S, <S as Simd>::V, <S as Simd>::V) -> <S as Simd>::V;

/// All that a CPU can do gives the same as loops. Results come in the usual order, whatever a register holds.
fn operations<S: Simd>(cpu: S, r: &mut Random) -> Vec<u8> {
    let mut out = vec![];
    let mut list = |kind: usize| -> [u8; CHUNK + 64] {
        core::array::from_fn(|i| match kind {
            0 => r.next() as u8,
            1 => r.below(4) as u8 * 85,
            2 => (r.below(2) as u8).wrapping_neg(),
            _ => (i * 7) as u8 % 32,
        })
    };
    let (a, b, mask, small) = (list(0), list(1), list(2), list(3));
    let mut to = [0; CHUNK + 64];
    let functions: [Two<S>; 15] = [
        |cpu, a, _| cpu.look_up_16(cpu.table(b"What's in a name"), cpu.and(a, cpu.all(15))),
        |cpu, a, b| cpu.and(a, b),
        |cpu, a, b| cpu.or(a, b),
        |cpu, a, b| cpu.without(a, b),
        |cpu, a, b| cpu.unless(cpu.negative(b), a),
        |cpu, a, b| cpu.max(a, b),
        |cpu, a, b| cpu.add(a, b),
        |cpu, a, b| cpu.plus(a, b),
        |cpu, a, b| cpu.minus(a, b),
        |cpu, a, b| cpu.above(a, b),
        |cpu, a, b| cpu.equal(a, b),
        |cpu, a, _| cpu.negative(a),
        |cpu, a, _| cpu.low_ones(a),
        |cpu, a, _| cpu.times_32(cpu.and(a, cpu.all(7))),
        |cpu, a, _| cpu.top_3(a),
    ];
    for f in functions {
        for at in (0..256).step_by(S::N) {
            cpu.store(&mut to, at, f(cpu, cpu.load(&a, at), cpu.load(&b, at)));
        }
        out.extend(&to[..256]);
    }
    // The whole list, one byte later
    let mut before = cpu.all(0);
    for at in (0..256).step_by(S::N) {
        let x = cpu.load(&a, at);
        cpu.store(&mut to, at, cpu.behind(before, x));
        before = x;
    }
    out.extend(&to[..256]);
    let table = core::array::from_fn(|i| (i * 5 + 3) as u8 % 128);
    for at in (0..256).step_by(S::N) {
        cpu.store(&mut to, at, cpu.choose(cpu.load(&mask, at), cpu.load(&a, at), cpu.load(&b, at)));
        cpu.store(&mut to, at + 256, cpu.look_up_32(&table, cpu.load(&small, at)));
    }
    for at in (0..256).step_by(64) {
        let masks = core::array::from_fn(|i| cpu.load(&mask, at + i * S::N % 64));
        out.extend(cpu.bits(masks).to_le_bytes());
    }
    out.extend(&to[..512]);
    // Numbers of 16 bits
    let numbers: [u16; CHUNK + 64] = core::array::from_fn(|i| a[i] as u16 | (b[(i + 9) % CHUNK] as u16) << 8);
    let others: [u16; CHUNK + 64] = core::array::from_fn(|i| if i % 3 == 0 { numbers[i] } else { !numbers[i] });
    let mut to_16 = [0; CHUNK + 64];
    let functions: [Two<S>; 6] = [
        |cpu, a, b| cpu.times_16(a, b),
        |cpu, a, _| cpu.shifted_16(a, 5),
        |cpu, a, b| cpu.add_16(a, b),
        |cpu, a, b| cpu.sub_16(a, b),
        |cpu, a, b| cpu.equal_16(a, b),
        |cpu, a, b| cpu.if_small_16(a, b),
    ];
    for f in functions {
        for at in (0..256).step_by(S::N) {
            let ([a, b], [c, d]) = (cpu.load_16(&numbers, at + 1), cpu.load_16(&others, at + 1));
            cpu.store_16(&mut to_16, at, [f(cpu, a, c), f(cpu, b, d)]);
        }
        out.extend(to_16[..256].iter().flat_map(|x| x.to_le_bytes()));
    }
    let offsets: [u16; CHUNK + 64] = core::array::from_fn(|i| (numbers[i] % 32768) >> (i % 16));
    let fours: Fours = core::array::from_fn(|i| (numbers[i] as u64) << 48 | (others[i] as u64) << 21 | a[i] as u64);
    for at in (0..256).step_by(S::N) {
        cpu.store(&mut to, at, cpu.symbols(cpu.load_16(&offsets, at)));
        let [low, high] = cpu.packed(cpu.load_16(&numbers, at));
        cpu.store(&mut to, at + 256, cpu.in_order(low));
        cpu.store(&mut to, at + 512, cpu.in_order(high));
        cpu.store_16(&mut to_16, at, cpu.twice(cpu.in_order(cpu.load(&mask, at))));
        let numbers = [at, at + S::N / 2].map(|first| cpu.add_16(cpu.numbers(), cpu.all_16(first as u16)));
        cpu.store_16(&mut to_16, at + 256, numbers);
        cpu.store_16(&mut to_16, at + 512, cpu.fours(&fours, at));
    }
    out.extend(&to[..768]);
    out.extend(to_16[..768].iter().flat_map(|x| x.to_le_bytes()));
    // Bytes as numbers
    let mut bytes = [0; 2 * PIECE + 32];
    for at in (0..256).step_by(S::N) {
        cpu.store_bytes(&mut bytes, at, cpu.load_bytes(a.first_chunk().unwrap(), at + 3));
    }
    for at in (0..128).step_by(S::N) {
        let last = cpu.load_bytes(&bytes, at + 6);
        cpu.store_bytes(&mut bytes, at, last);
    }
    out.extend(&bytes[..256]);
    // Comparisons
    for i in 0..100 {
        let part = |list: &[u8; CHUNK + 64], at: usize| -> [u8; 16] { *list[at..].first_chunk().unwrap() };
        let own = [part(&b, i), part(&b, 7), part(&b, 2 * i), part(&a, i)];
        let others = [part(&b, i), part(&b, i), part(&mask, i), part(&b, 3 * i)];
        let same = cpu.same(own.each_ref(), others.each_ref());
        out.extend(same.to_le_bytes());
        out.extend(cpu.same_32(b[i..].first_chunk().unwrap(), b[2 * i..].first_chunk().unwrap()).to_le_bytes());
    }
    // Rows of 16 numbers with 16 bits
    let lanes = |x: [S::V; 2]| -> [u16; 16] {
        core::array::from_fn(|k| {
            let others = core::array::from_fn(|i| if i == k { 0 } else { u16::MAX });
            cpu.least_16([0, 1].map(|half| cpu.plus_16(x[half], cpu.row_16(&others, half))))
        })
    };
    let mut row = [cpu.all(0); 2];
    for i in 0..64 {
        let part = |list: &[u16; CHUNK + 64], half| cpu.row_16(list[i..].first_chunk().unwrap(), half);
        row = cpu.pushed_16(row, cpu.one_16(numbers[i]));
        let new = [0, 1].map(|half| cpu.plus_16(part(&numbers, half), part(&others, half)));
        let prices = cpu.prices(&table, small[i..].first_chunk().unwrap());
        out.extend([row, new, prices].into_iter().flat_map(lanes).flat_map(|x| x.to_le_bytes()));
    }
    // Three sets with a few different strings. Neighbors share them, and some entries come a second time. The others are near the last
    // ones, or as far away as 16 bits allow, or farther.
    let (mut sets, mut first) = (zeroed::<rows::Table>().unwrap(), u32::MAX - (1 << 16));
    for i in 0..400 {
        let at = i - (i % 8 == 7) as usize;
        let hash = core::array::from_fn(|k| (numbers[at + k] as u32 % 3) << 17 | (numbers[at + k] as u32 / 3 % 3));
        first = first.wrapping_add([4, 4, 1 << 15, 4, 65_535, 3, 1 << 20, 0][i % 8]);
        out.extend(cpu.push(&mut sets, 17, &hash, first).iter().flat_map(|x| x.to_le_bytes()));
    }
    out.extend(sets[..3].iter().flatten().flat_map(|x| x.to_le_bytes()));
    let table: [[u8; 16]; 8] = core::array::from_fn(|i| core::array::from_fn(|j| (i * 77 + j * 11) as u8));
    for at in (0..320).step_by(S::N) {
        cpu.store(&mut to, at, cpu.look_up(table.each_ref().map(|part| cpu.table(part)), cpu.load(&a, at)));
    }
    out.extend(&to[..320]);
    // Rows and columns
    let [mut rows, mut back] = [[[[[0; 16]; 16]; 16]; LANES / 16]; 2];
    let chunk = Chunk::new(0, 0, CHUNK);
    path::turn(cpu.into(), chunk.size, path::turned(&a), &mut rows);
    path::turn(cpu.into(), chunk.size, &rows, &mut back);
    assert!(&back == path::turned(&a));
    for i in 0..CHUNK {
        assert_eq!(rows[i / 4096][i % 16][i / 16 % 16][i / 256 % 16], a[i]);
    }
    out
}

#[test]
fn operations_are_the_same() {
    for seed in 0..if cfg!(miri) { 1 } else { 20 } {
        #[allow(unused_variables)] // There may be nothing to compare it with.
        let want = operations(loops::Loops, &mut Random::new(seed));
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(cpu) = crate::cpu::Avx2::get() {
            assert!(operations(cpu, &mut Random::new(seed)) == want, "AVX2, {seed}");
        }
        #[cfg(any(
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        assert!(operations(crate::cpu::Neon::get(), &mut Random::new(seed)) == want, "NEON, {seed}");
    }
}
