//! Random inputs with random matches, cut into random blocks. `SEEDS=100000 cargo test deflate` runs more of them, and
//! with `SEED=2`, it is the next 100000. `SEEDS=1 SEED=5` only runs number 5.
//!
//! Miri is about a thousand times slower, so each level only gets a few small cases there. A new test with many cases or
//! large inputs needs `cfg!(miri)`, too.
use super::block::{BLOCK_MAX, HISTORY, MANY, Matches, PADDING, STORED_MAX, Segment, Stream};
use super::counts::{Counts, size_with};
use super::tables::{NUM_LITLEN_USED, NUM_OFFSET_USED, SYMBOLS, length_slot, offset_symbol};
use super::tokens::{CAPACITY, LENGTHS, List, Maker, OFFSETS, list_len};
use super::*;
use crate::cpu::limit_cpu_features;
use crate::mem::zeroed;
use crate::{Decompressor, Status};
use core::mem::replace;
use std::format;

/// Runs `f` with all that the CPU can do, and as if it were the simplest one of its kind. In Miri, both are the same.
fn simd_and_plain(mut f: impl FnMut()) {
    crate::cpu::cpu_features(); // Some functions only look at what is known already.
    for &features in &[!0, 0][..if cfg!(miri) { 1 } else { 2 }] {
        limit_cpu_features(features);
        f();
    }
    limit_cpu_features(!0);
}

/// All levels, also without the finder for small inputs, and with the plain versions of the others. In Miri, only one with
/// each finder: the others do the same with other numbers. The best level only has tests of its own there, because it takes more than
/// a minute for anything.
fn levels() -> impl Iterator<Item = u32> {
    let mut some = vec![0, 1, 8, PLAIN + 1, PLAIN + 2, PLAIN + 3];
    // Without SIMD, these have the finders of `PLAIN` and of the best level, too.
    if middle::Cpu::get().is_some() {
        some.extend([PASSES, ALONE + 1, ALONE + 4]);
    }
    (0..300).filter(move |level| Compressor::new(*level).is_some() && (!cfg!(miri) || some.contains(level)))
}

/// Runs this for all levels, side by side.
fn for_all_levels(f: impl Fn(u32, Compressor) + Sync) {
    let f = &f;
    std::thread::scope(|s| {
        levels().for_each(|level| drop(s.spawn(move || f(level, Compressor::new(level).unwrap()))));
    });
}
/// Of tests with many cases, each level takes some.
const SHARE: usize = 7;

/// The numbers of the random cases, usually so many
fn cases(usual: u64) -> impl Iterator<Item = u64> {
    let number = |name, default| std::env::var(name).map_or(default, |s| s.parse::<u64>().unwrap());
    let count = number("SEEDS", usual);
    let first = number("SEED", 1).saturating_sub(1) * count + 1;
    first..first + count
}

/// The random cases for a level. In Miri, there is a single one.
fn seeds(level: u32) -> impl Iterator<Item = u64> {
    let all = cases(if cfg!(miri) { SHARE as u64 } else { 200 });
    // The best level is slow and needs much more memory, so it gets fewer, above all with debug assertions.
    let share = (SHARE * if is_best(level) { less(level).max(4) } else { 1 }) as u64;
    all.filter(move |seed| (seed + level as u64).is_multiple_of(share))
}
/// With debug assertions, the best level is too slow for all cases. It gets one of so many.
fn less(level: u32) -> usize {
    if is_best(level) && cfg!(debug_assertions) { 7 } else { 1 }
}
/// Whether a level has the finder of the best one. Without SIMD, that's not only the best one itself.
fn is_best(level: u32) -> bool {
    matches!(Finder::of(level, middle::Cpu::get()), Some(Finder::Best(_)))
}

/// Counts of all symbols that a block may have
fn any_counts(seed: usize) -> Counts {
    core::array::from_fn(|symbol| {
        let there = symbol < NUM_LITLEN_USED || (OFFSETS..OFFSETS + NUM_OFFSET_USED).contains(&symbol);
        if there { 1 << (symbol * seed % 13) } else { 0 }
    })
}
/// What a block takes with codes for some of them, and with the static codes
fn block_sizes(stream: &mut Stream, counts: &Counts, seed: usize) -> [u64; 2] {
    [stream.size(counts, &any_counts(seed)), size_with(counts, &stream.constants.table)]
}

/// How often a block has each symbol. A match that is too long for a single token becomes several.
fn counts([mut at, end]: [usize; 2], input: &[u8], matches: &[[usize; 3]]) -> Counts {
    let mut counts = [0; SYMBOLS + 8];
    counts[EOB] = 1;
    for &[from, to, offset] in matches.iter().chain([&[end, end, 1]]) {
        input[at..from].iter().for_each(|&byte| counts[byte as usize] += 1);
        let mut left = to - from;
        while left != 0 {
            let len = if left > MAX_MATCH { MAX_MATCH.min(left - MIN_MATCH) } else { left };
            counts[LENGTHS + length_slot(len - MIN_MATCH).0] += 1;
            counts[OFFSETS + offset_symbol(offset as u32 - 1)] += 1;
            left -= len;
        }
        at = to;
    }
    counts
}

pub(crate) struct Random(pub(super) u64);

impl Random {
    pub(crate) fn new(seed: u64) -> Random {
        let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        for _ in 0..4 {
            r.next();
        }
        r
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }
    /// The same on 32-bit systems, so that a seed means the same case everywhere
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// The size of an input or of a block in it. In Miri, all are small, but none is tiny, as there are only a few.
    fn input_size(&mut self, n: usize) -> usize {
        if cfg!(miri) { 200 + self.below(800) } else { self.size(n) }
    }
    /// All magnitudes up to n are about as likely.
    pub(crate) fn size(&mut self, n: usize) -> usize {
        let bits = self.below(n.ilog2() as usize + 1) as u32;
        (self.below(2 << bits)).min(n)
    }
}

/// What there may be in the memory of a compressor or a decompressor before something else goes through it, such as this: if those
/// bytes are in places where nobody should look any more, it makes a difference to do so.
pub(crate) fn junk<'a>(r: &'a mut Random, next: &'a [u8]) -> impl FnMut(&mut [u8]) + 'a {
    let (mixed, mut kind, mut at) = (r.below(2) == 0, r.below(6), 0);
    move |number| {
        if mixed && r.below(200) == 0 {
            (kind, at) = (r.below(6), r.below(next.len() + 1));
        }
        match kind {
            0 => number.fill(0),
            1 => number.fill(0xff),
            2 => number.fill_with(|| r.next() as u8),
            3 => {
                number.fill(0);
                number.iter_mut().take(1).for_each(|byte| *byte = r.next() as u8);
            }
            _ => number.fill_with(|| {
                at += 1;
                next.get((at - 1) % next.len().max(1)).copied().unwrap_or(0)
            }),
        }
    }
}

/// Junk for a table with positions that go on from one stream to the next one, and for where the last one has `ended`. The table
/// may have up to `more` positions behind that. The highest bits of its entries are something else.
#[allow(dead_code)] // Only finders with SIMD have such a table.
pub(super) fn old_positions(table: &mut [u32], ended: &mut u64, bits: u32, more: usize, junk: &mut Junk) {
    let mut kind = [0];
    junk(&mut kind);
    if kind[0] % 2 == 0 {
        return; // What the last stream has left there is where the next one looks for the same bytes.
    }
    spoil(ended, junk);
    *ended %= (1 << bits) + 100_000;
    // Every second time, they run out soon, mostly in the middle of the next stream.
    if kind[0] % 4 == 1 {
        *ended = (1 << bits) - *ended % 200_000;
    }
    Zeroable::spoil(table, &mut |bytes| {
        junk(bytes);
        let entry = u32::from_ne_bytes(bytes.try_into().unwrap());
        let (any, last) = (entry % (1 << bits), *ended as u32 + more as u32 - 1);
        let position = match entry >> 6 & 3 {
            // Those from the end of the last stream are nearest to the next one.
            0 | 1 => last.saturating_sub(any % WINDOW_SIZE as u32),
            2 => last.saturating_sub(any),
            // These would be near when positions begin again.
            _ => last.min(any % 100_000),
        } % (1 << bits);
        bytes.copy_from_slice(&(entry >> bits << bits | position).to_ne_bytes());
    });
}

/// An input, and its matches with where each piece ends
pub(crate) struct Case {
    pub(crate) input: Vec<u8>,
    /// Whether each piece is a block. Otherwise, the encoder may join them, the more the higher the price of a block is.
    blocks: bool,
    price: u32,
    /// Whether it only gets half of the list, see [`Stream::learns`]
    learns: bool,
    pieces: Vec<(usize, Vec<[usize; 3]>)>,
}

pub(crate) fn random_case(seed: u64) -> Case {
    let mut r = Random::new(seed);
    let (mut input, mut pieces) = (Vec::new(), Vec::new());
    let size = r.input_size(200_000);
    let (longest_run, longest_match, piece_size) = (r.size(3000) + 1, r.size(2000) + 3, r.input_size(150_000) + 1);
    let (alphabet, first, skew) = (r.size(255) + 1, r.below(256), r.below(4));
    let few_offsets = r.below(3) == 0;
    while input.len() < size {
        let (from, mut matches) = (input.len(), Vec::new());
        while input.len() < size && input.len() - from < piece_size {
            for _ in 0..r.size(longest_run) {
                let mut b = r.below(alphabet);
                for _ in 0..skew {
                    b = b.min(r.below(alphabet));
                }
                input.push((first + b) as u8);
            }
            let at = input.len();
            if at > 0 {
                let len = (r.size(longest_match)).max(3);
                let offset = if few_offsets { 1 + r.below(2) } else { 1 + r.size(WINDOW_SIZE - 1) }.min(at);
                (0..len).for_each(|_| input.push(input[input.len() - offset]));
                matches.push([at, at + len, offset]);
            }
        }
        pieces.push((input.len(), matches));
    }
    let blocks = r.below(2) == 0;
    Case { input, blocks, price: [0, 500, 1 << 20][r.below(3)], learns: seed % 2 == 1, pieces }
}

impl Case {
    fn encode(&self, scratch: &mut Parts, out: &mut [u8]) -> Result<usize, NoSpace> {
        let (mut out, mut from) = (BitWriter::new(out), 0usize);
        let mut stream = Stream::new(&self.input, &mut out, scratch);
        (stream.price, stream.learns) = (self.price, self.learns);
        stream.forget();
        for (end, matches) in &self.pieces {
            let base = from.saturating_sub(4096);
            let list: Vec<_> = matches.iter().map(|m| [m[0] - base, m[1] - base, m[2]]).collect();
            let tokens = matches.iter().fold(*end, |tokens, m| tokens + 1 - (m[1] - m[0]));
            let counts = counts([from, *end], &self.input, matches);
            let matches = list_of(base, &list, 0x5555_5555);
            if !self.blocks {
                stream.add(&matches, *end)?;
            } else if self.pieces.len() == 1 && tokens % 2 == 0 && *end <= 1 << 15 {
                // A single piece is a block in any case, so then `blocks` is just a random choice. The list has room for all of its tokens.
                stream.few = true;
                stream.add(&matches, *end)?;
            } else {
                let sizes = block_sizes(&mut stream, &counts, *end);
                stream.block(*end, &matches, sizes)?;
            }
            from = *end;
        }
        Ok(stream.finish())
    }
}

/// How long a match is, compared with a loop over single bytes, also close to the start and to the end of the input
#[test]
fn equal_bytes() {
    let mut r = Random::new(3);
    for _ in 0..if cfg!(miri) { 500 } else { 200_000 } {
        let rare = 1 + r.below(40);
        let bytes: Vec<u8> = (0..1 + r.below(100)).map(|_| (r.below(rare) == 0) as u8).collect();
        let at = 1 + r.below(bytes.len());
        // Half of the time, it begins with one of the first 4 bytes.
        let most = [at, at.min(4)][r.below(2)];
        let (offset, limit) = (at - r.below(most), at + r.below(120));
        let same = (at..limit.min(bytes.len())).take_while(|&i| bytes[i] == bytes[i - offset]).count();
        assert_eq!(batches::equal(&bytes, limit, at, offset), same, "{at} of {}, -{offset}, to {limit}", bytes.len());
    }
}

/// Data that changes its kind again and again: noise, few different bytes, runs, repeated parts of any length (some of them
/// too far away), and words
pub(crate) fn mixed_input(seed: u64) -> Vec<u8> {
    let mut r = Random::new(seed);
    let (size, longest) = (r.input_size(300_000), r.size(50_000) + 1);
    let mut input: Vec<u8> = Vec::new();
    while input.len() < size {
        let len = r.size(longest) + 1;
        let first = r.next() as u8;
        match r.below(5) {
            0 => input.extend((0..len).map(|_| r.next() as u8)),
            1 => {
                let values = r.size(60) + 2;
                input.extend((0..len).map(|_| first.wrapping_add(r.below(values) as u8)));
            }
            2 => input.extend((0..len).map(|_| first)),
            3 => {
                let offset = (r.size(WINDOW_SIZE + 300) + 1).min(input.len());
                (0..len.min(offset * len)).for_each(|_| input.push(input[input.len() - offset]));
            }
            _ => {
                let words: Vec<u64> = (0..r.size(200) + 1).map(|_| r.next()).collect();
                while r.below(len) > 2 {
                    let word = words[r.below(words.len())];
                    input.extend(&word.to_le_bytes()[..word as usize % 6 + 2]);
                }
            }
        }
    }
    if cfg!(miri) {
        input.truncate(size); // The last piece can be much larger than the rest.
    }
    input
}

/// Data that is made of copies in many ways: from the same distance again and again, as in logs and tables, with something changed,
/// missing or new behind each one, all of about the same length or not, from anywhere or a bit too far away, and of a few bytes
/// again and again. Between them, there are runs, counters, and bytes whose codes are all equally long.
fn copies(seed: u64) -> Vec<u8> {
    let mut r = Random::new(seed);
    let (size, longest) = (r.input_size(300_000), r.size(100_000) + 100);
    let mut input: Vec<u8> = (0..r.size(300) + 1).map(|_| r.next() as u8).collect();
    while input.len() < size {
        let end = (input.len() + r.size(longest) + 1).min(size + 1000);
        let (kind, len, between, equal) = (r.below(8), r.size(600) + 3, r.size(40), r.below(2) == 0);
        let mut offset = 1 + r.size(if kind == 3 { 300 } else { WINDOW_SIZE + 20 });
        let mut counter = r.next() as u32 as usize;
        while input.len() < end {
            let len = if equal { len } else { r.size(len) + 1 };
            match kind {
                0..5 => {
                    if kind == 4 {
                        offset = 1 + r.below(WINDOW_SIZE + 20);
                    }
                    let offset = offset.min(input.len());
                    (0..len).for_each(|_| input.push(input[input.len() - offset]));
                }
                5 => input.resize(input.len() + len, r.next() as u8),
                6 => input.extend(format!("{counter:09}").bytes()),
                _ => input.push(r.next() as u8 >> (offset % 8) << (len % 3)),
            }
            match kind {
                0 | 1 => match r.below(3) {
                    0 => input.push(r.next() as u8),
                    1 => *input.last_mut().unwrap() = r.next() as u8,
                    _ => offset = (offset + r.below(9)).saturating_sub(4).max(1),
                },
                2 | 4 | 5 => (0..r.below(between + 1)).for_each(|_| input.push(r.next() as u8)),
                _ => counter += 1,
            }
        }
    }
    input
}

/// Tables of many KB with different columns, so finders change what they look up in the middle of a stream. Strings that go through noise
/// are rarely seen again. What an old position leads to then has some equal bytes by chance, as there are only a few rows. So it's seen
/// in the output if the finder's table has something else.
fn tables(seed: u64) -> Vec<u8> {
    let mut r = Random::new(seed);
    let [size, least, most] = if cfg!(miri) { [1000, 100, 400] } else { [100_000, 5000, 40_000] };
    let mut input = Vec::new();
    while input.len() < size {
        let columns: Vec<_> = (0..1 + r.below(12)).map(|_| [3, 20, 256, 0, 0, 1][r.below(6)]).collect();
        let (rows, first) = (2 << r.below(8), r.next() as u8);
        for i in 0..(least + r.below(most)) / columns.len() {
            let row = r.below(rows);
            for (k, &values) in columns.iter().enumerate() {
                let byte = match values {
                    0 => row * (2 * k + 91) >> 1, // Each row has its own bytes here.
                    1 => i >> 10,
                    _ => r.below(values),
                };
                input.push(first.wrapping_add(byte as u8));
            }
        }
    }
    input
}

/// A random input of any kind
fn any_input(seed: u64) -> Vec<u8> {
    match seed % 4 {
        0 => random_case(seed / 4).input,
        1 => mixed_input(seed),
        2 => tables(seed),
        _ => copies(seed),
    }
}

pub(super) fn check(packed: &[u8], content: &[u8], what: &str) {
    let mut out = vec![0; content.len()];
    let done = Decompressor::new().decompress(Format::Raw, packed, &mut out);
    let done = done.unwrap_or_else(|e| panic!("{what}: {e:?}"));
    assert_eq!((done.read, done.written), (packed.len(), content.len()), "{what}");
    assert!(out == content, "{what}: wrong output");
}

#[test]
fn random_matches() {
    let mut scratch = Parts::new();
    simd_and_plain(|| {
        for seed in cases(if cfg!(miri) { 3 } else { 150 }) {
            let case = random_case(seed);
            if case.input.is_empty() {
                continue;
            }
            let bound = compress_bound(Format::Raw, case.input.len());
            let mut out = vec![0xa5; bound + 100];
            let size =
                case.encode(&mut scratch, &mut out[..bound]).unwrap_or_else(|_| panic!("seed {seed}: over the limit"));
            assert!(out[bound..].iter().all(|&b| b == 0xa5));
            check(&out[..size], &case.input, &format!("seed {seed}"));
            // The size doesn't depend on the room, and one byte less is an error.
            let mut tight = vec![0; size];
            assert_eq!(case.encode(&mut scratch, &mut tight), Ok(size), "seed {seed}");
            assert!(tight == out[..size], "seed {seed}");
            for less in [1, 2, 9, size / 2, size] {
                let less = case.encode(&mut scratch, &mut tight[..size.saturating_sub(less)]);
                assert_eq!(less, Err(NoSpace), "seed {seed}");
            }
        }
    });
}

/// The matches that take the most room in the list of tokens, with as many literals between them as fit in there, and
/// some more
#[test]
fn full_lists() {
    if cfg!(miri) {
        return;
    }
    let mut scratch = Parts::new();
    for literals in [0, 1, 7, 8, 9, 31, 32, 33, 61, 62, 63, 64, 65, 110] {
        for len in [34, 35, 257, 258, 259, 260, 261, 515, 516, 517, 518, 519, 775, 1000] {
            let (mut input, mut matches) = (vec![7u8], Vec::new());
            for i in 0..1500 {
                (0..literals).for_each(|k| input.push((i * 7 + k * k) as u8));
                let (at, offset) = (input.len(), 1 + i % input.len().min(1000));
                (0..len).for_each(|_| input.push(input[input.len() - offset]));
                matches.push([at, at + len, offset]);
            }
            // As one piece, and as many that may become one block
            for (size, learns) in [(1500, false), (1500, true), (70, false), (70, true)] {
                let pieces = matches.chunks(size).map(|part| (part.last().unwrap()[1], part.to_vec())).collect();
                let input = input.clone();
                let case = Case { input, blocks: false, price: 1 << 20, learns, pieces };
                let mut out = vec![0; compress_bound(Format::Raw, case.input.len())];
                simd_and_plain(|| {
                    let size = case.encode(&mut scratch, &mut out).unwrap();
                    check(&out[..size], &case.input, &format!("{literals} literals, matches of {len}"));
                });
            }
        }
    }
}

/// The matches with these starts, ends and offsets, and with `left` behind them
fn list_of(base: usize, all: &[[usize; 3]], left: u32) -> Box<Matches> {
    const FEW: usize = 1 << 10;
    const MANY: usize = 1 << 16;
    let mut matches: Box<Matches> = if all.len() + Matches::SLACK < FEW {
        zeroed::<Matches<[u32; 3 * FEW]>>().unwrap()
    } else {
        zeroed::<Matches<[u32; 3 * MANY]>>().unwrap()
    };
    (matches.base, matches.count) = (base, all.len());
    let room = matches.lists.len() / 3;
    for (k, list) in matches.lists.chunks_exact_mut(room).enumerate() {
        for (i, to) in list[1..].iter_mut().take(all.len() + Matches::SLACK).enumerate() {
            *to = all.get(i).map_or(left, |one| one[k] as u32);
        }
    }
    matches
}

/// What is behind the last match in the lists doesn't matter: it's left from other inputs.
#[test]
fn behind_the_matches() {
    let mut list = zeroed::<List<[[u8; 4]; list_len(CAPACITY)]>>().unwrap();
    simd_and_plain(|| {
        for len in [3, 34, 35, 300] {
            let (input, start, end) = (vec![7; 105 + len], 100, 100 + len);
            let tokens = [0, 0x5555_5555, !0].map(|left| {
                let matches = list_of(0, &[[start, end, 1]], left);
                let mut maker = Maker::new(&input, [0, input.len()], &matches);
                let (words, _) = maker.fill(&mut *list, 0);
                assert!(maker.is_done());
                list.words[..words].to_vec()
            });
            assert!(tokens[0] == tokens[1] && tokens[1] == tokens[2], "a match of {len} bytes");
        }
    });
}

/// Matches that are as long as a piece may be, behind lists of tokens that are more or less full
#[test]
fn longest_matches() {
    if cfg!(miri) {
        return;
    }
    let mut scratch = Parts::new();
    for groups in [0, 5000, 9000, 10_900, 11_000, 15_000, 20_000] {
        // Each of them takes three words: two literals and a match.
        let (mut input, mut matches) = (vec![7u8], Vec::new());
        for i in 0..groups {
            input.extend([i as u8, (i >> 3) as u8]);
            let at = input.len();
            (0..3).for_each(|_| input.push(input[input.len() - 2]));
            matches.push([at, at + 3, 2]);
        }
        let mut pieces = vec![(input.len(), matches)];
        for len in [BLOCK_MAX, 3 * MAX_MATCH + 1, BLOCK_MAX - 1] {
            let at = input.len();
            input.resize(at + len, input[at - 1]);
            pieces.push((input.len(), vec![[at, at + len, 1]]));
        }
        let mut case = Case { input, blocks: false, price: 0, learns: true, pieces };
        let mut out = vec![0; compress_bound(Format::Raw, case.input.len())];
        simd_and_plain(|| {
            for (price, learns) in [(0, true), (1 << 20, true), (0, false)] {
                (case.price, case.learns) = (price, learns);
                let size = case.encode(&mut scratch, &mut out).unwrap();
                check(&out[..size], &case.input, &format!("{groups} groups, price {price}, learns: {learns}"));
                assert!(
                    size < 2 * BLOCK_MAX / 1000 + 5 * groups,
                    "{groups} groups, price {price}, learns: {learns}: {size} bytes"
                );
            }
        });
    }
}

/// Blocks of random bytes and blocks that are only a bit smaller when compressed
#[test]
fn never_larger_than_stored() {
    let (mut r, mut scratch) = (Random(77), Parts::new());
    let sizes = [1, 2, 100, STORED_MAX - 1, STORED_MAX, STORED_MAX + 1, 200_000];
    let blocks = [1, 7, 100, 5000, 40_000, 65_535, 65_536, 190_000];
    let (sizes, blocks) = if cfg!(miri) { (&sizes[..3], &blocks[1..3]) } else { (&sizes[..], &blocks[..]) };
    for &size in sizes {
        for &block in blocks {
            if size / block > 10_000 {
                continue; // Nearly all of them would be the same.
            }
            for range in [256, 250, 200] {
                let input: Vec<u8> =
                    (0..size).map(|i| r.below(if i / block % 2 == 0 { 256 } else { range }) as u8).collect();
                let mut out = vec![0; compress_bound(Format::Raw, size)];
                let mut writer = BitWriter::new(&mut out);
                let mut stream = Stream::new(&input, &mut writer, &mut scratch);
                let mut from = 0;
                for end in (block..size).step_by(block).chain([size]) {
                    let counts = counts([from, end], &input, &[]);
                    let sizes = block_sizes(&mut stream, &counts, 1);
                    stream.block(end, &list_of(0, &[], 0), sizes).unwrap();
                    from = end;
                }
                let n = stream.finish();
                check(&out[..n], &input, &format!("size {size}, blocks of {block}, {range} values"));
            }
        }
    }
}

/// Data that has been compressed before mostly gets a tiny bit smaller with codes. Only the best level has a use for that.
#[test]
fn blocks_that_hardly_shrink_are_stored() {
    for_all_levels(|level, mut c| {
        let n = if cfg!(miri) { 300 } else { 300_000 };
        // So many of 1000 bytes are 0 on top of those that would be anyway.
        for (zeros, codes) in [(0, false), (10, false), (60, true)] {
            let mut r = Random(3);
            let input: Vec<u8> = (0..n).map(|_| if r.below(1000) < zeros { 0 } else { r.next() as u8 }).collect();
            let packed = c.compress_to_vec(Format::Raw, &input);
            check(&packed, &input, &format!("level {level}, {zeros} zeros"));
            let is_stored = packed.len() == compress_bound(Format::Raw, n);
            assert!(
                is_stored != (codes && level != 0) || cfg!(miri) || is_best(level),
                "level {level}, {zeros} zeros: {}",
                packed.len()
            );
        }
    });
}

/// Levels 1 and 2 only count some of the tokens and literals. If the others are quite different, each one still has a codeword, and nothing
/// gets larger than stored bytes.
#[test]
fn samples_that_mislead() {
    let mut r = Random(8);
    let mut scratch = Parts::new();
    let mut compress = |input: &[u8], all: &[[usize; 3]], ends: &mut dyn Iterator<Item = usize>, name: &str| {
        let mut out = vec![0; compress_bound(Format::Raw, input.len())];
        let mut writer = BitWriter::new(&mut out);
        let mut stream = Stream::new(input, &mut writer, &mut scratch);
        stream.price = block::SAMPLED;
        for end in ends.chain([input.len()]) {
            // All matches are in the last piece.
            let all = if end == input.len() { all } else { &[] };
            stream.add(&list_of(0, all, 0), end).unwrap_or_else(|_| panic!("{name}: larger than stored bytes"));
        }
        let n = stream.finish();
        check(&out[..n], input, name);
        n
    };
    // Which of so many tokens or literals are in a sample
    let counted = |n: usize| {
        let (mut counted, mut next) = (vec![false; n + 3], 0);
        while next < n {
            counted[next..next + 3].fill(true);
            next += 17 + (next >> 8 & 2);
        }
        counted
    };
    // The first piece, which is counted as a whole, has the same bytes as the samples of the others. The codewords of the rest are so long
    // that it has to be stored after all, which nobody knows before the block has been written.
    for values in [1, 60] {
        let pieces = if cfg!(miri) { vec![MANY] } else { (MANY - 10..MANY + 6).chain(16380..16390).collect() };
        for piece in pieces {
            let is_counted = counted(piece);
            for size in [2 * piece, 3 * piece + 1] {
                let input: Vec<u8> = (0..size)
                    .map(|i| if i < piece || is_counted[i % piece] { r.below(values) as u8 } else { r.next() as u8 })
                    .collect();
                let name = format!("{size} bytes, pieces of {piece}, {values} values");
                block::MISLED.set(0);
                let n = compress(&input, &[], &mut (piece..size).step_by(piece), &name);
                // Smaller pieces are always counted as a whole, and so is the last one.
                // One value leaves enough short codewords, and in pieces that are just large enough for a sample, 60 of them look too bad.
                assert_eq!(block::MISLED.get() > 0, values == 60 && piece > 5 * MANY, "{name}: {n}");
                // What was larger than expected is stored now.
                assert!(block::MISLED.get() == 0 || n > size, "{name}: {n}");
            }
        }
    }
    // With stacked borrows, Miri takes more than half an hour for the matches below.
    if cfg!(miri) {
        return;
    }
    // The last symbols of both codes only come where nobody looks.
    let mut input: Vec<u8> = (0..WINDOW_SIZE).map(|_| r.next() as u8).collect();
    let (mut all, mut tokens, is_counted) = (vec![], 0, counted(5000));
    while tokens < 5000 {
        let [len, offset] = if is_counted[tokens] || is_counted[tokens + 1] || r.below(9) != 0 {
            [4, 100]
        } else {
            [MAX_MATCH, WINDOW_SIZE]
        };
        let at = input.len();
        all.push([at, at + len, offset]);
        (at..at + len).for_each(|i| input.push(input[i - offset]));
        input.push(r.next() as u8);
        tokens += 2 + (len == MAX_MATCH) as usize;
    }
    compress(&input, &all, &mut [WINDOW_SIZE].into_iter(), "matches");
}

/// The number of stored blocks is exact below 4 GB, and never too small.
#[test]
fn number_of_stored_blocks() {
    let mut r = Random(6);
    for i in 0..if cfg!(miri) { 100 } else { 1_000_000 } {
        // Up to all lengths that a slice can have, and as often near a multiple of the largest block
        let mut len = (r.next() >> 1 >> r.below(63)) as usize & isize::MAX as usize;
        if i % 2 == 0 {
            len = (len / STORED_MAX * STORED_MAX + r.below(5)).saturating_sub(2) & isize::MAX as usize;
        }
        let (blocks, exact) = (block::more_blocks(len), (len.max(1) - 1) as u64 / STORED_MAX as u64);
        assert!(exact <= blocks && blocks <= exact + (len as u64 >> 32), "{len} bytes: {blocks}, and not {exact}");
    }
}

#[test]
fn all_small_sizes() {
    for_all_levels(small_sizes);
}

fn small_sizes(level: u32, mut c: Compressor) {
    let mut r = Random(5);
    let noise: Vec<u8> = (0..300).map(|_| r.next() as u8).collect();
    let words =
        b"the quick brown fox jumps over the lazy dog and the other quick fox jumps over the brown dog; ".repeat(4);
    let mut out = [0; 400];
    let abc = b"abc".repeat(100);
    let inputs = [&words[..300], &noise, &[0; 300], &abc];
    for (i, data) in inputs[..if cfg!(miri) { 1 } else { 4 }].iter().enumerate() {
        for len in (0..=300).step_by(if cfg!(miri) { 150 } else { [1, 7][is_best(level) as usize] }) {
            let format = [Format::Raw, Format::Zlib, Format::Gzip][(len + i) % 3];
            let packed = c.compress_to_vec(format, &data[..len]);
            assert!(!packed.is_empty() && packed.len() <= compress_bound(format, len), "level {level}, {len} bytes");
            let done = Decompressor::new().decompress(format, &packed, &mut out[..len]).unwrap();
            assert_eq!((done.read, done.written, &out[..len]), (packed.len(), len, &data[..len]), "level {level}");
            // Some inputs with all outputs that are too small, the others only with the largest one
            for room in if len % 16 == 9 { 0 } else { packed.len() - 1 }..packed.len() {
                let done = c.compress(format, &data[..len], &mut out[..room]);
                assert_eq!(done, Err(CompressError::NoSpace), "level {level}, {len} bytes, room for {room}");
            }
        }
    }
}

/// Pieces of random inputs, with one compressor for all, so that each finds what the ones before it left behind
#[test]
fn small_inputs() {
    for_all_levels(|level, mut c| {
        for seed in seeds(level) {
            let input = random_case(seed).input;
            let mut r = Random(seed | 1);
            for _ in 0..if cfg!(miri) { 2 } else { 8 } {
                let len = r.size(40_000).min(input.len());
                let from = r.below(input.len() - len + 1);
                let (piece, what) = (&input[from..][..len], format!("level {level}, seed {seed}, {len} from {from}"));
                let packed = c.compress_to_vec(Format::Raw, piece);
                assert!(!packed.is_empty() && packed.len() <= compress_bound(Format::Raw, len), "{what}");
                check(&packed, piece, &what);
                let mut tight = vec![0; packed.len()];
                assert_eq!(c.compress(Format::Raw, piece, &mut tight), Ok(packed.len()), "{what}");
                assert!(tight == packed, "{what}");
                let less = c.compress(Format::Raw, piece, &mut tight[..packed.len() - 1]);
                assert_eq!(less, Err(CompressError::NoSpace), "{what}");
            }
        }
    });
}

/// One match at every distance and of every length, at the start, the end and in the middle of the input
#[test]
fn small_distances_and_lengths() {
    let mut r = Random(9);
    let noise: Vec<u8> = (0..20_000).map(|_| r.next() as u8).collect();
    for_all_levels(|level, mut c| {
        let mut case = level as usize;
        let distances = (1..300).chain([511, 512, 513, 4095, 4096, 4097, 8191, 8192, 8193, 16_300, 16_380]);
        for distance in distances.step_by(if cfg!(miri) { 45 } else { 1 }) {
            for len in [3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 64, 65, 257, 258, 259, 260, 261, 262, 515, 516, 517, 1000] {
                for behind in [0, 1, 2, 3, 7, 8, 9, 40] {
                    case += 1;
                    if !case.is_multiple_of(if cfg!(miri) { 301 } else { [13, 91][is_best(level) as usize] }) {
                        continue;
                    }
                    let mut input = noise[..distance].to_vec();
                    (0..len).for_each(|_| input.push(input[input.len() - distance]));
                    input.extend(&noise[10_000..][..behind]);
                    let packed = c.compress_to_vec(Format::Raw, &input);
                    check(&packed, &input, &format!("level {level}: {len} from {distance} before, {behind} behind"));
                }
            }
        }
    });
}

/// What a compressor has done before doesn't change its output, whatever is left of it in memory, and it needs no more room than
/// it uses.
#[test]
fn random_inputs() {
    for_all_levels(|level, mut c| {
        for seed in seeds(level) {
            let input = any_input(seed);
            let what = format!("level {level}, seed {seed}");
            c.spoil(&mut junk(&mut Random::new(seed), &input));
            let packed = c.compress_to_vec(Format::Raw, &input);
            assert!(!packed.is_empty() && packed.len() <= compress_bound(Format::Raw, input.len()), "{what}");
            check(&packed, &input, &what);
            let new = Compressor::new(level).unwrap().compress_to_vec(Format::Raw, &input);
            assert!(new == packed, "{what}, with a new compressor");
        }
    });
}

/// When a compressor is gone, its memory waits for the next one. That one has the same output as with new memory, whatever is left
/// in there.
#[test]
fn memory_of_another() {
    let test = |level| {
        for (i, seed) in seeds(level).enumerate() {
            limit_cpu_features([!0, 0][if cfg!(miri) { 0 } else { i % 2 }]);
            let mut c = Compressor::new(level).unwrap();
            let input = any_input(seed);
            c.spoil(&mut |_| ()); // Now it has all that it ever needs.
            c.parts.all().for_each(|part| part.clear());
            let expected = c.compress_to_vec(Format::Raw, &input);
            // Tests run at the same time, so sometimes another compressor gets a part of it first.
            let got_all = (0..1000).any(|_| {
                c.spoil(&mut junk(&mut Random::new(seed), &input));
                let old: Vec<usize> = c.parts.all().map(|part| part.place()).collect();
                drop(replace(&mut c, Compressor::new(level).unwrap()));
                assert!(c.parts.all().next().is_none());
                let packed = c.compress_to_vec(Format::Raw, &input);
                assert!(packed == expected, "level {level}, seed {seed}: it makes a difference what was in the memory");
                c.parts.all().all(|part| old.contains(&part.place()))
            });
            assert!(got_all, "level {level}, seed {seed}: another compressor always has the memory");
        }
    };
    // Miri only uses one core and changes threads at any time, so all levels at once would nearly always take each other's memory.
    if cfg!(miri) { levels().for_each(test) } else { for_all_levels(|level, _| test(level)) }
}

/// The documentation of [`free_unused_memory`] and the header for C say how much memory can wait.
#[test]
fn waiting_memory() {
    let mut all = std::collections::BTreeMap::new();
    for level in 0..=MAX_LEVEL {
        let mut c = Compressor::new(level).unwrap();
        if level != 0 {
            c.spoil(&mut |_| ());
        }
        let parts: Vec<_> = c.parts.all().map(|part| (part.place(), part.size())).collect();
        let size: usize = parts.iter().map(|part| part.1).sum();
        std::println!("level {level}: {size} bytes");
        let most = match level {
            0 => 0,
            1..=3 => 1_200_000,
            PASSES | BEST => 749_999,
            _ => 1_649_999,
        };
        assert!(size <= most);
        // The next one gets the same memory if no other test is faster, so sizes stand for the types here.
        all.extend(parts.iter().map(|part| (part.1, ())));
    }
    assert!(all.keys().sum::<usize>() <= 2_100_000);
    assert!(size_of::<stream::Buffers>() <= 250_000);
}

/// Compresses an input in segments that end at these places. Each of them comes from memory of its own, with no more history
/// than there has to be, or a bit more, and with nothing behind it, or with zeros. Behind those places in
/// `forget`, matches don't refer to anything in front.
///
/// With a number for `chance`, the finders do what they do by chance, too: see [`block::CHANCE`].
fn in_segments(
    c: &mut Compressor,
    input: &[u8],
    ends: &[usize],
    forget: &[usize],
    chance: u64,
    r: &mut Random,
) -> Vec<u8> {
    block::CHANCE.set(chance);
    let (mut out, mut bits) = (Vec::new(), Bits::default());
    let (mut from, mut start, mut skipped) = (0, 0, 0);
    for (i, &to) in ends.iter().enumerate() {
        if forget.contains(&from) {
            (start, skipped) = (from, 0);
        }
        let more = if r.below(2) == 0 { r.size(40_000) } else { r.below(40_000) };
        let first = from.saturating_sub(HISTORY + more).max(start);
        let mut memory = input[first..to].to_vec();
        if r.below(2) == 0 {
            memory.resize(memory.len() + PADDING + r.size(if cfg!(miri) { 100 } else { 100_000 }), 0);
        }
        if first - start > 1 << 16 {
            skipped = r.below(4) << 17; // Only the lowest 17 bits of the position matter, see `denser`.
        }
        let last = i + 1 == ends.len();
        let (input, padded) = (&memory[..to - first], &memory[..]);
        let base = first - start + skipped;
        let segment = Segment {
            input,
            padded,
            from: from - first,
            unwritten: 0,
            base,
            last,
            closed: last || forget.contains(&to),
            known: false,
        };
        let len = to - from;
        let room = (bits.size % 8).div_ceil(8) as usize + len + 5 * len.div_ceil(STORED_MAX).max(last as usize);
        let whole = out.len() - (bits.size % 8 != 0) as usize;
        out.resize(whole + room, 0xa5);
        let mut writer = BitWriter::after(&mut out[whole..], bits);
        c.segment(segment, &mut writer).unwrap();
        bits = writer.bits();
        out.truncate(whole + bits.bytes());
        from = to;
    }
    block::CHANCE.set(0);
    out
}

/// The ends of up to `most` segments with up to `longest` bytes each, behind the first `from` bytes of an input. A quarter of them is
/// next to a multiple of 16 KB, where a batch, the window, or what the first batch has in front of it can begin. Many inputs begin with a
/// segment that is about as long as the window.
///
/// Finders see zeros behind the end of a segment, so a match can go on there, but the next segment may begin with something else. In
/// more than half of the inputs, there are many places for that: runs of zeros at the start, where the window begins again, and on one
/// side of an end or on both, with other bytes between them; and what is in front of an end is also somewhere else, with zeros behind it.
/// Most of these are so short that a finder doesn't compare more than 8 bytes. Other matches go on in the next segment.
fn cut(r: &mut Random, input: &mut [u8], from: usize, longest: usize, most: usize) -> Vec<usize> {
    let size = input.len();
    // A dictionary can be in front, of which a part counts.
    let first = [0, from, from.saturating_sub(HISTORY)][r.below(3)];
    let (mut ends, mut at) = (vec![], from);
    if r.below(3) == 0 && size - first > WINDOW_SIZE + 8 {
        at = at.max(first + WINDOW_SIZE - 8 + r.below(17));
        ends.push(at);
    }
    while at < size && ends.len() < most {
        let border = first + (at - first + (r.below(3) << 14)).next_multiple_of(1 << 14);
        let to = match r.below(8) {
            0 => border + r.below(9),
            1 => border + 16 - r.below(33).min(border + 16 - at),
            _ => at + r.size(longest),
        };
        at = to.clamp(at, size);
        ends.push(at);
    }
    ends.push(size);

    let one_of = [1, 1, 1, 4, 30][r.below(5)];
    // What is between zeros, if it's always the same
    let same = (r.below(2) == 0).then(|| 1 + r.below(255) as u8);
    let windows = [0, WINDOW_SIZE, 1 << 16, 1 << 17].map(|place| (first + place).min(size));
    for place in windows.into_iter().chain(ends.iter().copied()).filter(|&place| place >= from) {
        if r.below(one_of) != 0 {
            continue;
        }
        let [mut before, mut between, behind] =
            [(); 3].map(|_| if r.below(3) == 0 { r.size(300) } else { r.below(9) } + 1);
        if r.below(2) == 0 {
            before = 1 + r.below(6);
            between = 1 + r.below(7 - before);
        }
        let next = size.min(place + r.below(5) * r.below(2));
        let to = size.min(next + if r.below(4) == 0 { 0 } else { 7 + behind });
        let room = place - from;
        // Behind a match, finders look at every place.
        if r.below(2) == 0 && room > 400 {
            input[place - before - 20..place - before].fill(place as u8);
        }
        match r.below(4) {
            0 => input[place - before.min(room)..place].fill(0),
            1 | 2 if room > 2 * before + between => {
                let old = place - before - between - r.size((room - 2 * before - between).min(WINDOW_SIZE));
                input.copy_within(place - before..place, old - before);
                input[old..old + between].fill(0);
            }
            3 if room > before => {
                let old = place - before - r.size((room - before).min(WINDOW_SIZE));
                let len = (before + behind).min(size - place + before);
                input.copy_within(old..old + len, place - before);
                continue;
            }
            _ => (),
        }
        input[place..next].fill_with(|| same.unwrap_or(1 + r.below(255) as u8));
        input[next..to].fill(0);
    }
    ends
}

/// Inputs in segments of all sizes, with and without what was before them
#[test]
fn segments() {
    for_all_levels(|level, mut c| {
        for seed in seeds(level) {
            let (mut input, mut r) = (any_input(seed), Random::new(seed));
            // Many inputs are small, but much of what can go wrong is where the first window ends.
            while !cfg!(miri) && r.below(8) < 6 && input.len() < 80_000 {
                input.extend(any_input(r.next()));
            }
            let (longest, forget) = (if cfg!(miri) { 500 } else { r.size(100_000) + 1 }, r.below(3) == 0);
            let most = if cfg!(miri) { 4 } else { [1000, 30][is_best(level) as usize] };
            let ends = cut(&mut r, &mut input, 0, longest, most);
            let forget: Vec<usize> = ends.iter().copied().filter(|_| forget && r.below(4) == 0).collect();
            let chance = if r.below(2) == 0 { seed << 20 | 1 << 63 } else { 0 };
            let packed = in_segments(&mut c, &input, &ends, &forget, chance, &mut r);
            check(&packed, &input, &format!("level {level}, seed {seed}"));
            c.spoil(&mut junk(&mut Random::new(seed), &input));
            let again = in_segments(&mut c, &input, &ends, &forget, chance, &mut r);
            assert!(packed == again, "level {level}, seed {seed}: it makes a difference what is around the segments");
        }
    });
}

/// Matches with what was before the segment are found as well as others.
#[test]
#[cfg_attr(miri, ignore)] // `segments` has history, too, with less data.
fn history() {
    for_all_levels(|level, mut c| {
        if level == 0 {
            return;
        }
        let mut r = Random::new(level as u64);
        let mut input: Vec<u8> = (0..20_000).map(|_| r.next() as u8).collect();
        (0..180_000).for_each(|_| input.push(input[input.len() - 20_000]));
        let whole = c.compress_to_vec(Format::Raw, &input).len();
        let mut bad = false;
        for size in [1000, 10_000, 65_536, 100_000] {
            let ends: Vec<usize> = (1..).map(|i| input.len().min(i * size)).take(200_000usize.div_ceil(size)).collect();
            let packed = in_segments(&mut c, &input, &ends, &[], 0, &mut r);
            check(&packed, &input, &format!("level {level}, segments of {size}"));
            std::println!("level {level}, segments of {size}: {} bytes, not {whole}", packed.len());
            // It depends on where the segments end whether the long match gets a block of its own, or one together with the rest. At levels 1
            // and 2, a block has to save more.
            let block = if level % ALONE <= 2 { block::SAMPLED as usize / 8 } else { 60 };
            bad |= packed.len() > whole + block + ends.len() * 30;
        }
        assert!(!bad, "level {level}");
    });
}

/// Short messages, which all go to the finder for small inputs. It moves its text whenever there is no more room behind it.
#[test]
#[cfg_attr(miri, ignore)] // There is no unsafe code in that.
fn short_messages() {
    for_all_levels(|level, mut c| {
        let mut r = Random::new(level as u64);
        let mut input: Vec<u8> = (0..10_000).map(|_| r.next() as u8).collect();
        (0..190_000).for_each(|_| input.push(input[input.len() - 10_000]));
        for longest in [100, small::MOST - 100] {
            let mut ends = vec![100];
            while ends[ends.len() - 1] < input.len() {
                ends.push(input.len().min(ends[ends.len() - 1] + r.below(longest) + 100));
            }
            let packed = in_segments(&mut c, &input, &ends, &[], 0, &mut r);
            check(&packed, &input, &format!("level {level}, messages of up to {longest} bytes"));
            // Everything but the first 10,000 bytes is a repeat.
            let most = 10_000 + 6 * ends.len() + 5 * (input.len() / MAX_MATCH);
            assert!(level == 0 || packed.len() < most, "level {level}: {} bytes, not {most}", packed.len());
        }
    });
}

/// The finder for small inputs marks where its text ends, also when the text is as long as it can get. Otherwise, the output would depend
/// on what was in the memory behind it.
#[test]
#[cfg_attr(miri, ignore)]
fn full_text() {
    let mut c = Compressor::new(6).unwrap();
    for seed in 0..100 {
        let mut r = Random::new(seed);
        let words = [(); 3000].map(|_| (0..3 + r.below(6)).map(|_| r.next() as u8).collect::<Vec<u8>>());
        let input = [(); 12_000].map(|_| &words[r.below(3000)][..]).concat();
        // After 273 messages of 120 bytes, for example, it would be one byte too long.
        for size in [104, 117, 120] {
            let ends: Vec<usize> = (1..).map(|i| i * size).take_while(|&end| end < 40_000).collect();
            let input = &input[..ends[ends.len() - 1]];
            let packed = in_segments(&mut c, input, &ends, &[], 0, &mut r);
            check(&packed, input, "full text");
            c.spoil(&mut junk(&mut Random::new(seed), input));
            let again = in_segments(&mut c, input, &ends, &[], 0, &mut r);
            assert!(
                packed == again,
                "seed {seed}, messages of {size} bytes: it makes a difference what is behind the text"
            );
        }
    }
}

/// Matches that are cut by the end of a segment, and go on for a few bytes in the next one
#[test]
fn cut_matches() {
    for_all_levels(|level, mut c| {
        let mut r = Random::new(level as u64);
        let rests = if cfg!(miri) { vec![26] } else { (0..40).flat_map(|rest| [rest; 5]).collect() };
        for rest in rests {
            let mut input: Vec<u8> = (0..1000).map(|_| r.next() as u8).collect();
            (0..200 + rest).for_each(|_| input.push(input[input.len() - 1000]));
            input.extend((0..300).map(|_| r.next() as u8));
            let packed = in_segments(&mut c, &input, &[1200, input.len()], &[], 0, &mut r);
            check(&packed, &input, &format!("level {level}, {rest} bytes of the match in the second segment"));
        }
    });
}

/// The finder for long matches, with an input that is small enough for Miri. It only takes over if there are more than 16 KB left
/// behind a piece. The second and the third segment begin in the middle of a match.
#[test]
fn long_matches() {
    let (mut r, mut input) = (Random::new(1), Vec::new());
    let mut record: Vec<u8> = (0..300).map(|_| r.next() as u8).collect();
    while input.len() < 40_000 {
        record[r.below(300)] = r.next() as u8;
        input.extend(&record);
    }
    let packed = in_segments(&mut Compressor::new(2).unwrap(), &input, &[36_100, 38_100, input.len()], &[], 0, &mut r);
    check(&packed, &input, "long matches");
}

/// Blocks end and finders take turns at random places, whatever the data is like: nothing gets lost, and there is always enough
/// room for the output.
#[test]
#[cfg_attr(miri, ignore = "takes too long, and finders_in_turn runs the same code")]
fn finders_by_chance() {
    for_all_levels(|level, mut c| {
        for seed in seeds(level) {
            let (mut r, mut input) = (Random::new(seed), Vec::<u8>::new());
            let noise = 150_000;
            while input.len() < 400_000 {
                input.extend((0..r.size(noise)).map(|_| r.next() as u8));
                match r.below(3) {
                    0 => input.extend((0..r.size(noise)).map(|_| b"etaoin shrdlu"[r.below(13)])),
                    1 => {
                        // So few short matches that it's hardly worth a block
                        for _ in 0..r.size(noise) / 200 {
                            let from = input.len().saturating_sub(r.size(20_000));
                            input.extend_from_within(from..input.len().min(from + r.size(8)));
                            input.extend((0..r.below(200)).map(|_| r.next() as u8));
                        }
                    }
                    _ => {
                        let end = input.len() + r.size(noise);
                        while input.len() < end {
                            let from = input.len().saturating_sub(r.size(32768));
                            input.extend_from_within(from..input.len().min(from + r.size(400)));
                            input.push(r.next() as u8);
                        }
                    }
                }
            }
            // A whole number of stored blocks of the largest size leaves the least room.
            if r.below(3) == 0 {
                input.truncate(input.len() / 65535 * 65535);
            }
            let ends = cut(&mut r, &mut input, 0, 1 << 18, 2);
            let what = format!("level {level}, seed {seed}");
            let chance = seed << 20 | 1 << 63;
            block::CHANCE.set(chance);
            let mut packed = vec![0; compress_bound(Format::Raw, input.len())];
            let len = c.compress(Format::Raw, &input, &mut packed).expect(&what);
            check(&packed[..len], &input, &what);
            check(
                &in_segments(&mut c, &input, &ends, &[], !chance | 1 << 63, &mut r),
                &input,
                &format!("{what}, in segments"),
            );
        }
    });
}

/// Long matches, tables of numbers and other data in turn, so that one finder takes over from another one again and again
#[test]
fn finders_in_turn() {
    for_all_levels(|level, mut c| {
        // The best level only has one finder.
        for seed in seeds(level).take(if cfg!(miri) { 0 } else { [6, 1][is_best(level) as usize] }) {
            let (mut r, mut input) = (Random::new(seed), Vec::<u8>::new());
            while input.len() < 400_000 {
                // Records that are copies of one of the last ones, with some bytes changed. If they are short, that's no work for
                // the finder for long matches.
                let (size, distance, changes) = (r.size(2000) + 8, r.size(40) + 1, r.below(4));
                let mut record: Vec<u8> = (0..size).map(|_| b' ' + r.below(64) as u8).collect();
                for _ in 0..(r.size(100_000) + 20_000) / size {
                    if r.below(distance) == 0 && input.len() > 40 * size {
                        let from = input.len() - size * (r.below(39) + 1);
                        record = input[from..][..size].to_vec();
                    }
                    (0..changes).for_each(|_| record[r.below(size)] = r.next() as u8);
                    input.extend(&record);
                }
                input.extend((0..r.size(60_000)).map(|_| r.below(7) as u8));
                // Noise, and tables of numbers, each of them with a counter, noise and a small number in each row
                input.extend((0..r.size(100_000)).map(|_| r.next() as u8));
                let (step, noise) = (r.next() as u32 >> 20, r.size(1 << 24) as u64 + 1);
                for i in 0..r.size(10_000) as u32 {
                    let row = [i * step, (r.next() % noise) as u32, r.below(40) as u32];
                    input.extend(row.iter().flat_map(|x| x.to_le_bytes()));
                }
            }
            let what = format!("level {level}, seed {seed}");
            let packed = c.compress_to_vec(Format::Raw, &input);
            check(&packed, &input, &what);
            assert!(
                Compressor::new(level).unwrap().compress_to_vec(Format::Raw, &input) == packed,
                "{what}, with a new compressor"
            );
            let ends: Vec<usize> =
                (1..).map(|i| input.len().min(i * 70_000)).take(input.len().div_ceil(70_000)).collect();
            check(&in_segments(&mut c, &input, &ends, &[], 0, &mut r), &input, &format!("{what}, in segments"));
        }
    });
}

/// A match that is longer than any piece may be
#[test]
fn long_runs() {
    if cfg!(miri) {
        return;
    }
    let input = vec![7; BLOCK_MAX + 1000];
    for_all_levels(|level, mut c| {
        let packed = c.compress_to_vec(Format::Raw, &input);
        check(&packed, &input, &format!("level {level}"));
        assert!(level == 0 || packed.len() < input.len() / 500, "level {level}: {} bytes", packed.len());
    });
}

/// Streams of short and long messages with all kinds of flushes, some with a dictionary, one after the other with the same
/// compressor. A new one has the same output, and it gets the memory of one that is gone if no other test is faster.
#[test]
fn streams() {
    for_all_levels(|level, _| {
        let mut used = StreamCompressor::new(level, Format::Raw).unwrap();
        for seed in seeds(level) {
            let mut input = any_input(seed);
            let (mut r, what) = (Random::new(seed), format!("level {level}, seed {seed}"));
            let dictionary = r.below(2) != 0 || cfg!(miri);
            let mut at = if dictionary { r.size(input.len().clamp(1, STORED_MAX)).min(input.len()) } else { 0 };
            // Messages of a stream have about the same size. The best level gets few of them: each one takes it milliseconds, however
            // short it is.
            let longest = if cfg!(miri) { 500 } else { r.size(60_000) + 1 };
            let most = if cfg!(miri) { 4 } else { [1000, 30][is_best(level) as usize] };
            let mut ends = cut(&mut r, &mut input, at, longest, most).into_iter();
            // For the decoder, the dictionary is a stored block in front.
            let mut packed = vec![0];
            packed.extend([at as u16, !(at as u16)].iter().flat_map(|n| n.to_le_bytes()));
            packed.extend(&input[..at]);
            let [mut new, mut gone] = [(); 2].map(|_| StreamCompressor::new(level, Format::Raw).unwrap());
            // Different junk: with the same, nobody would notice that the output depends on it.
            for (c, seed) in [(&mut used, seed), (&mut gone, !seed)] {
                c.spoil(&mut junk(&mut Random::new(seed), &input));
            }
            drop(gone);
            for c in [&mut used, &mut new] {
                c.reset_with_dictionary(Format::Raw, &input[..at]);
            }
            while !used.is_done() {
                let to = ends.next().unwrap();
                let flush = match r.below(8) {
                    _ if to == input.len() => Flush::Finish,
                    0 => Flush::None,
                    1 => Flush::Full,
                    _ => Flush::Sync,
                };
                let [a, b] = [&mut used, &mut new].map(|c| {
                    let mut out = vec![0xa5; c.compress_bound(to - at)];
                    let p = c.compress(&input[at..to], &mut out, flush).unwrap();
                    assert_eq!((p.read, p.status == Status::Done), (to - at, flush == Flush::Finish), "{what}");
                    out.truncate(p.written);
                    out
                });
                assert!(a == b, "{what}: a new compressor has another output");
                packed.extend(a);
                at = to;
            }
            check(&packed, &input, &what);
        }
    });
}

/// From level 4 on, what is inside of a match can be found again, however long that is.
#[test]
#[cfg_attr(miri, ignore)]
fn after_long_matches() {
    for_all_levels(|level, mut c| {
        if level % ALONE < 4 {
            return;
        }
        let mut sizes = vec![];
        for length in [30_000, 65_536, 65_600, 100_000, 131_072 + 100, 200_000].into_iter().step_by(less(level)) {
            let mut r = Random::new(7);
            let mut input: Vec<u8> = (0..20_000).map(|_| r.next() as u8).collect();
            (0..length).for_each(|_| input.push(input[input.len() - 20_000]));
            let end = input.len();
            for _ in 0..200 {
                let from = end - 61 - r.below(19_000);
                input.extend_from_within(from..from + 60);
                input.push(r.next() as u8);
            }
            let packed = c.compress_to_vec(Format::Raw, &input);
            check(&packed, &input, &format!("level {level}, length {length}"));
            sizes.push(packed.len());
        }
        // Most of that is the string at the start. Without the others, there would be 9000 bytes more.
        assert!(sizes.iter().all(|&size| size < 23_000), "level {level}: {sizes:?}");
    });
}

/// Where long matches end, another finder goes on, while random bytes may still wait to be stored. Whatever is left then, nothing gets lost.
#[test]
#[cfg_attr(miri, ignore)]
fn rests_after_long_matches() {
    for_all_levels(|level, mut c| {
        for case in 0..if is_best(level) { 20 } else { 400 } {
            let mut r = Random::new(case);
            let mut input: Vec<u8> = (0..1000).map(|_| r.next() as u8).collect::<Vec<_>>().repeat(20 + r.below(60));
            let random = r.below(5) * r.size(20_000);
            input.extend((0..random).map(|_| r.next() as u8));
            // Around the sizes that make a difference, or any
            let around = [0, batches::FEW, 1 << 14, (1 << 14) + batches::FEW][r.below(4)];
            let rest = if r.below(4) == 0 { r.below(20_000) } else { (around + r.below(9)).saturating_sub(4) };
            input.extend((0..rest).map(|_| b'a' + r.below(4) as u8));
            check(&c.compress_to_vec(Format::Raw, &input), &input, &format!("level {level}, case {case}"));
        }
    });
}

/// Letters with 2 or 3 bytes, as in UTF-8, begin with the same ones again and again. Level 3 must not take that for a table of numbers.
#[test]
#[cfg_attr(miri, ignore)]
fn no_table_in_texts() {
    let mut r = Random::new(1);
    for lead in [&[0xd0][..], &[0xe3, 0x81]] {
        let mut letter = || [lead, &[0x80 + r.below(64) as u8]].concat();
        let words: Vec<Vec<u8>> = (0..300).map(|i| (0..2 + i % 7).flat_map(|_| letter()).collect()).collect();
        let mut input = vec![];
        while input.len() < 100_000 {
            input.extend(&words[r.below(300) * r.below(300) / 300]);
            input.push(b' ');
        }
        let [two, three] = [2, 3].map(|level| {
            let packed = Compressor::new(level).unwrap().compress_to_vec(Format::Raw, &input);
            check(&packed, &input, &format!("level {level}"));
            // The same for short messages
            [packed.len(), messages(level, &input, 300)]
        });
        assert!(three[0] <= two[0] && three[1] <= two[1], "{three:?} bytes at level 3, {two:?} at level 2");
    }
}

/// Level 9 needs fewer bytes than level 8 for text between copies of some KB, too. No data goes from it to the finder for long matches,
/// because it would come back again and again.
#[test]
#[cfg_attr(miri, ignore)]
fn level_9_does_all_itself() {
    let mut r = Random::new(1);
    let words = [(); 2000].map(|_| r.next() >> 24);
    let mut input = vec![];
    for _ in 0..20 {
        let end = input.len() + 6000;
        while input.len() < end {
            let some = 1 + r.below(words.len());
            input.extend_from_slice(words[r.below(some)].to_string().as_bytes());
        }
        let from = input.len().saturating_sub(9000 + r.below(3000));
        for i in from..from + 8000 {
            input.push(input[i % input.len()]);
        }
    }
    simd_and_plain(|| {
        let [less, more] = [PASSES, PASSES - 1].map(|level| {
            let mut c = Compressor::new(level).unwrap();
            let packed = c.compress_to_vec(Format::Raw, &input);
            check(&packed, &input, &format!("level {level}"));
            assert!(level != PASSES || c.parts.repeats.is_none());
            packed.len()
        });
        assert!(less < more, "{less} bytes at level 9, {more} at level 8");
    });
}

/// The finder for long matches needs no memory of its own if it can work in the tables of the other one, which begins anew when it
/// takes over again.
#[test]
#[cfg_attr(miri, ignore)]
fn finders_share_memory() {
    let mut r = Random::new(1);
    let mut input = vec![];
    for _ in 0..3 {
        input.extend((0..200_000).map(|_| b'a' + r.below(20).min(r.below(20)) as u8));
        for _ in 0..500 {
            let from = input.len() - 1000 - r.below(20_000);
            input.extend_from_within(from..from + 300 + r.below(600));
        }
    }
    simd_and_plain(|| {
        for level in 1..PASSES {
            let mut c = Compressor::new(level).unwrap();
            let packed = c.compress_to_vec(Format::Raw, &input);
            check(&packed, &input, &format!("level {level}"));
            assert_eq!(c.parts.repeats.is_none(), c.parts.middle.is_some(), "level {level}");
        }
    });
}

/// If there are only two values, level 9 also finds that matches are often better than literals. And of matches with 258 bytes, it takes
/// the nearest ones, as in long runs behind a few other bytes.
#[test]
#[cfg_attr(miri, ignore)]
fn two_values() {
    let mut r = Random::new(1);
    let digits: Vec<u8> = (0..200_000).map(|_| b"01"[r.below(2)]).collect();
    let runs: Vec<u8> = (0..80_000).flat_map(|i| vec![i as u8 % 2; r.below(4) + 1]).collect();
    let mut blocks = vec![0; 100 * 4096];
    blocks.chunks_mut(4096).for_each(|block| block[..40].fill_with(|| r.below(5) as u8));
    for input in [&digits, &runs, &blocks] {
        simd_and_plain(|| {
            let [less, more] = [PASSES, PASSES - 1].map(|level| {
                let packed = Compressor::new(level).unwrap().compress_to_vec(Format::Raw, input);
                check(&packed, input, &format!("level {level}"));
                packed.len()
            });
            assert!(less < more, "{less} bytes at level 9, {more} at level 8");
        });
    }
}

/// The size of a stream with a flush after every `size` bytes
fn messages(level: u32, input: &[u8], size: usize) -> usize {
    let (mut c, mut out) = (StreamCompressor::new(level, Format::Raw).unwrap(), vec![0; 2 * size + 1000]);
    input.chunks(size).map(|part| c.compress(part, &mut out, Flush::Sync).unwrap().written).sum()
}

/// Level 1 finds what is the same in messages of a few bytes, too.
#[test]
fn tiny_messages() {
    let (mut r, n) = (Random::new(1), if cfg!(miri) { 9 } else { 1000 });
    let words = [(); 20].map(|_| [(); 7].map(|_| b'a' + r.below(26) as u8));
    for size in 1..=9 {
        let same = b"status? \n"[..size].repeat(n);
        let any: Vec<u8> = (0..n).flat_map(|_| words[r.below(20)][..size.min(7)].to_vec()).collect();
        for input in [&same, &any] {
            let [one, two] = [1, 2].map(|level| messages(level, input, size.min(input.len() / n)));
            assert!(
                one <= two + two / 50 || cfg!(miri),
                "messages of {size} bytes: {one} at level 1, {two} at level 2"
            );
        }
    }
}

/// Each level knows the strings that begin in one message and end in another one, however short these are. So a text that came in pieces
/// takes a few bytes when it comes again, with something else behind it.
#[test]
fn strings_across_messages() {
    let mut r = Random::new(1);
    let mut text: Vec<u8> = (0..if cfg!(miri) { 20 } else { 600 }).map(|_| b"etaoin shrdlu"[r.below(13)]).collect();
    text.push(b'.');
    simd_and_plain(|| {
        for level in levels().filter(|&level| level > 0 && level <= MAX_LEVEL) {
            for size in [1, 2, 5, 14, 15, 16, 100] {
                let (mut c, mut out) = (StreamCompressor::new(level, Format::Raw).unwrap(), vec![0; 2000]);
                for part in text[..text.len() - 1].chunks(size) {
                    assert!(c.compress(part, &mut out, Flush::Sync).unwrap().read == part.len());
                }
                let last = c.compress(&text, &mut out, Flush::Sync).unwrap().written;
                assert!(last <= 32, "level {level}: {last} bytes for a text that came in messages of {size} bytes");
            }
        }
    });
}

/// Short messages end up in static blocks. There, a literal takes 8 bits even if the stream only has three different ones. So the levels that
/// look for the cheapest way have to take matches that wouldn't pay in a block with codes of its own.
#[test]
fn messages_in_static_blocks() {
    let mut r = Random::new(1);
    let text: Vec<u8> = (0..if cfg!(miri) { 60 } else { 6000 }).map(|_| b"abc"[r.below(3)]).collect();
    simd_and_plain(|| {
        for &size in if cfg!(miri) { &[10][..] } else { &[3, 5, 10, 30] } {
            let mut least = usize::MAX;
            for level in levels().filter(|level| (4..=MAX_LEVEL).contains(level)) {
                let (mut c, mut out, mut sum) = (StreamCompressor::new(level, Format::Raw).unwrap(), vec![0; 200], 0);
                for message in text.chunks(size) {
                    let done = c.compress(message, &mut out, Flush::Sync).unwrap();
                    assert!(done.read == message.len());
                    sum += done.written;
                }
                if level < PASSES {
                    least = least.min(sum);
                }
                assert!(sum <= least, "level {level}: {sum} bytes instead of {least} for messages of {size} bytes");
            }
        }
    });
}

/// From level 3 on, a message of 64 bytes gets codes of its own if they make it shorter: here, four different letters without any matches
/// take a bit more than 2 bits each.
#[test]
fn few_different_letters() {
    // Every three letters in a row are there once.
    let mut text = b"aaa".to_vec();
    while text.len() < 64 {
        let new = |&next: &u8| !text.windows(3).any(|w| *w == [text[text.len() - 2], text[text.len() - 1], next]);
        text.push((b'a'..=b'd').rev().find(new).unwrap());
    }
    simd_and_plain(|| {
        for level in levels().filter(|level| (1..=MAX_LEVEL).contains(level)) {
            let size = Compressor::new(level).unwrap().compress_to_vec(Format::Raw, &text).len();
            assert!(if level <= 2 { size == 66 } else { size < 40 }, "level {level}: {size} bytes");
        }
    });
}

/// What gets stored without a try with static codes: for that, it needs 32 bytes from 144 on, 9 more for each byte in a match, and less than
/// one match for each 128 bytes. With debug assertions, the encoder tries them all the same, and compares the sizes.
#[test]
fn static_codes_in_vain() {
    let mut matches = zeroed::<Matches<[u32; 3 * 64]>>().unwrap();
    let mut are_in_vain = |large: usize, lens: &[u32]| {
        let input: Vec<u8> = (0..1000).map(|i| if i < large { 144 } else { 143 }).collect();
        matches.count = lens.len();
        let [start, end, _] = matches.parts::<64>();
        for (i, len) in lens.iter().enumerate() {
            start[i + 1] = 100 * i as u32;
            end[i + 1] = start[i + 1] + len;
        }
        block::are_in_vain(&Segment::whole(&input), &*matches)
    };
    assert!(!are_in_vain(31, &[]) && are_in_vain(32, &[]));
    assert!(!are_in_vain(94, &[4, 3]) && are_in_vain(95, &[4, 3]));
    assert!(are_in_vain(900, &[3; 6]) && !are_in_vain(900, &[3; 7]));
}

/// At level 1, the finder for small inputs keeps a stream that begins with the shortest messages. But it takes none over, because each
/// change would take as long as hundreds of these messages.
#[test]
fn only_one_change() {
    let (input, mut out) = (vec![b'a'; 20_000], vec![0; 1000]);
    let mut c = StreamCompressor::new(1, Format::Raw).unwrap();
    let mut has_it = |c: &mut StreamCompressor, size: usize| {
        let done = c.compress(&input[..size], &mut out, Flush::Sync).unwrap();
        assert!(done.read == size);
        c.whole().seen == SMALL
    };
    for size in [5, 7, 1, 7, 3, 2] {
        assert!(has_it(&mut c, size), "{size} bytes");
    }
    for size in [8].into_iter().chain([4; 300]) {
        assert!(!has_it(&mut c, size), "{size} bytes behind a longer message");
    }
    c.reset_with_dictionary(Format::Raw, &input);
    assert!(!has_it(&mut c, 4), "behind a dictionary");
}

/// The finder for small inputs gets the first message of a stream, too, if it isn't long. The others have to start for it, which can take
/// them 8 times as long as all of the message. The documentation of [`Compressor`] says how little memory that needs.
#[test]
fn small_starts() {
    let mut r = Random::new(1);
    let input: Vec<u8> = (0..4096).map(|_| b"etaoin shrdlu"[r.below(13)]).collect();
    simd_and_plain(|| {
        for level in 1..PASSES {
            let i = level.min(4) as usize - 1;
            // Whole inputs, and messages with a flush behind them
            let most = match middle::Cpu::get() {
                Some(_) => [[128, 512, 1024, 2048][i], [256, 512, 512, 2048][i]],
                None => [[512, 2048, 2048, 4096][i]; 2],
            };
            for (most, flushed) in most.into_iter().zip([false, true]) {
                for size in [7, 100, most] {
                    if cfg!(miri) && size > 100 {
                        continue;
                    }
                    let mut c = Compressor::new(level).unwrap();
                    let input = &input[..size];
                    let packed = in_segments(&mut c, input, &[size, size][!flushed as usize..], &[], 0, &mut r);
                    let what = format!("level {level}, {size} bytes, with a flush: {flushed}");
                    check(&packed, input, &what);
                    let memory: usize = c.parts.all().map(|part| part.size()).sum();
                    // On ARM CPUs that aren't Apple's, counters take twice as much.
                    assert!(memory < 250_000, "{what}: {memory} bytes of memory");
                }
            }
        }
    });
}

/// Nothing refers to a message with a full flush behind it. So it takes no more than it does alone: the same finder does it, with tables
/// of the same size.
#[test]
fn full_flushes() {
    let mut r = Random::new(1);
    let words =
        [(); 200].map(|_| (0..2 + r.below(8)).map(|_| b'a' + r.below(26) as u8).chain(*b" ").collect::<Vec<u8>>());
    for_all_levels(|level, mut c| {
        let mut r = Random::new(level as u64);
        let sizes = [1, 100, 300, 200, 600, 1500, 3000, 5000, 20_000];
        for &size in &sizes[..if level == 0 { 0 } else { if cfg!(miri) { 3 } else { 9 } }] {
            let message: Vec<u8> = (0..size).flat_map(|_| &words[r.below(200)]).take(size).copied().collect();
            let alone = c.compress_to_vec(Format::Raw, &message).len();
            let mut c = Compressor::new(level).unwrap();
            // Three of them, and an empty block at the end, with 10 bits
            let (input, ends) = (message.repeat(3), [1, 2, 3, 3].map(|i| i * size));
            let packed = in_segments(&mut c, &input, &ends, &ends[..3], 0, &mut r);
            let what =
                format!("level {level}, {size} bytes: {} for three messages, {alone} for one alone", packed.len());
            check(&packed, &input, &what);
            // Each one alone ends with a whole byte. Stored blocks begin with one, too.
            assert!(packed.len() + 3 >= 3 * alone && packed.len() <= 3 * alone + 2, "{what}");
        }
    });
}

/// Positions in the table of a fast finder go on from one segment to the next one. When they begin again, everything that can still be
/// found keeps its distance. Everything else is too far away, and all that other streams have left there.
#[test]
#[cfg_attr(miri, ignore)]
fn positions_begin_again() {
    use super::batches::{POSITION_BITS, ROUND, Table, shift};
    let (input, least) = (vec![0; 170_000], (WINDOW_SIZE + ROUND) as u64);
    let most = (1 << POSITION_BITS) - ROUND as u64;
    let near = 1..=WINDOW_SIZE as i64;
    for (from, base) in [(0, 0), (40_000, 0), (40_000, 1 << 28)] {
        for used in [least + 3, most / 2, most - 130_001, most - 130_000, most - 129_998, most - 1, most, most + 5000] {
            // A segment only comes later in a stream if the one before has ended below the limit.
            if from != 0 && used > most {
                continue;
            }
            // Every fourth distance from the end of the last segment, also of what has been looked up behind it
            let old: Vec<(i64, u32)> =
                (0..1 << 14).map(|i| (4 * i - 190 + used as i64 % 4, i as u32 * 7919 % 1024)).collect();
            let entry = |&(distance, bits): &(i64, u32)| {
                let position = (used as i64 - distance).max(0) as u32 % (1 << POSITION_BITS);
                bits << POSITION_BITS | position
            };
            let mut table: Box<Table> = old.iter().map(entry).collect::<Vec<_>>().try_into().unwrap();
            let mut ended = used;
            let segment = Segment { from, base, ..Segment::whole(&input) };
            let start = shift(&mut table, &mut ended, &segment).wrapping_add((base + from) as u32) as i64;
            let what = format!("a segment at {from} of a stream, {used} positions in use");
            assert_eq!(ended, start as u64 + (input.len() - from) as u64, "{what}");
            assert!(start as u64 >= least && ended <= most, "{what}: it begins at {start}");
            for (&(distance, bits), &new) in old.iter().zip(&*table) {
                let now = start - (new % (1 << POSITION_BITS)) as i64;
                if from != 0 && distance <= WINDOW_SIZE as i64 && distance <= used as i64 {
                    assert!(now == distance && new >> POSITION_BITS == bits, "{what}: {distance} became {now}");
                } else {
                    assert!(!near.contains(&now) && now > 0, "{what}: {distance} became {now}");
                }
            }
        }
    }
}

/// A message of a table can begin with letters. It is looked up like the rest of the table nevertheless.
#[test]
#[cfg_attr(miri, ignore)]
fn tables_in_messages() {
    // 8 letters in each row, and 16 numbers that only change in their lowest byte
    let (mut r, mut input) = (Random::new(1), vec![]);
    let columns: Vec<u32> = (0..16).map(|_| r.next() as u32 & !0xff).collect();
    for _ in 0..2000 {
        input.extend((0..8).map(|_| b'a' + r.below(26) as u8));
        input.extend(columns.iter().flat_map(|column| (column | r.below(256) as u32).to_le_bytes()));
    }
    // 10 rows in each message, which begins with the letters or with the numbers
    let [letters, numbers] = [0, 8].map(|from| messages(3, &input[from..], 720));
    assert!(letters < numbers + numbers / 100, "{letters} bytes, {numbers} if the messages begin with numbers");
}

/// At level 1 with SIMD, and from level 4 on, all of a dictionary counts, however short the message is.
#[test]
#[cfg_attr(miri, ignore)]
fn large_dictionaries() {
    for level in middle::Cpu::get().map(|_| 1).into_iter().chain(4..=MAX_LEVEL) {
        let (mut r, mut c) = (Random::new(1), StreamCompressor::new(level, Format::Raw).unwrap());
        for size in [9_000, 16_000, WINDOW_SIZE] {
            let dictionary: Vec<u8> = (0..size).map(|_| r.next() as u8).collect();
            for _ in 0..if is_best(level) { 3 } else { 30 } {
                // Five strings from anywhere in the dictionary, with 20 bytes each
                let strings = [0; 5].map(|_| dictionary[r.below(size - 20)..].first_chunk::<20>().copied().unwrap());
                c.reset_with_dictionary(Format::Raw, &dictionary);
                let n = c.compress(strings.as_flattened(), &mut [0; 200], Flush::Finish).unwrap().written;
                // It would be about 18 more for each one that isn't found.
                assert!(n < 25, "level {level}: {n} bytes with a dictionary of {size}");
            }
        }
    }
}

/// Behind a large dictionary, messages don't get larger than with the finder of the first levels, which only knows its end.
#[test]
#[cfg_attr(miri, ignore)]
fn messages_behind_dictionaries() {
    let mut r = Random::new(1);
    // In each row, a number that goes up, and small ones. Most of the bytes are zeros, so literals seem to be cheap, but the matches
    // with 3 bytes count.
    let table: Vec<u8> = (0..5000)
        .flat_map(|i| [100_000 + 3 * i as u32, r.below(200) as u32, r.below(20) as u32].map(u32::to_le_bytes))
        .flatten()
        .collect();
    let words = [(); 60].map(|_| (0..3 + r.below(8)).map(|_| (b'a' + r.below(26) as u8) as char).collect::<String>());
    let json: String = (0..900)
        .map(|i| {
            let [a, b] = [(); 2].map(|_| &words[r.below(60)]);
            let (n, m, old) = (r.below(1000), r.below(100), r.below(2) == 0);
            format!("{{\"id\": {i}, \"name\": \"{a} {b}\", \"tags\": [\"{b}\", {n}], \"price\": {n}.{m}, \"old\": {old}}},\n")
        })
        .collect();
    for input in [&table, json.as_bytes()] {
        let (dictionary, rest) = input.split_at(16_000);
        for length in [96, 300] {
            let size = |level| -> usize {
                let mut c = StreamCompressor::new(level, Format::Raw).unwrap();
                let one = |message| {
                    c.reset_with_dictionary(Format::Raw, dictionary);
                    c.compress(message, &mut vec![0; 2 * length + 100], Flush::Finish).unwrap().written
                };
                rest.chunks_exact(length).take(50).map(one).sum()
            };
            let most = size(3);
            for level in [4, 5, 6, 7, 8, PASSES, PLAIN + 4] {
                let size = size(level);
                assert!(size < most, "level {level}, {length} bytes: {size} is more than {most}");
            }
        }
    }
}

/// What is in the tables of the middle levels' finder doesn't matter to the finder for long matches, which can work there.
#[test]
fn long_matches_in_the_tables() {
    let mut r = Random::new(1);
    let mut input: Vec<u8> = (0..600).map(|_| r.below(256) as u8).collect();
    for _ in 0..6 {
        let from = r.below(input.len() - 400);
        input.extend_from_within(from..from + 300 + r.below(100));
    }
    let (mut middle, mut memory, mut out) = (None, Parts::new(), vec![0; 2 * input.len()]);
    let finder = Reused::<Middle>::get(&mut middle).unwrap().repeats();
    spoil(finder, &mut |bytes| bytes.fill_with(|| r.below(256) as u8));
    let mut writer = BitWriter::new(&mut out);
    let mut stream = Stream::new(&input, &mut writer, &mut memory);
    (stream.long, stream.least) = (true, 22);
    finder.compress(true, 4, &mut stream).unwrap();
    let size = stream.finish();
    check(&out[..size], &input, "long matches");
    assert!(size < 750, "{size} bytes");
}

/// Where long matches end and text begins, the finder for them doesn't go through all of a piece before it gives that back.
#[test]
#[cfg_attr(miri, ignore)]
fn text_after_long_matches() {
    let mut r = Random::new(1);
    let words: Vec<Vec<u8>> = (0..500).map(|i| (0..2 + i % 7).map(|_| b'a' + r.below(26) as u8).collect()).collect();
    let input: Vec<u8> =
        (0..10_000).flat_map(|_| [&words[r.below(500) * r.below(500) / 500][..], b" "].concat()).collect();
    let (mut memory, mut out) = (Parts::new(), vec![0; 2 * input.len()]);
    let mut out = BitWriter::new(&mut out);
    let mut stream = Stream::new(&input, &mut out, &mut memory);
    (stream.long, stream.least) = (true, 22);
    let mut finder = None;
    Reused::<Repeats>::get(&mut finder).unwrap().compress(true, 4, &mut stream).unwrap();
    assert!(!stream.long && stream.at() < 8000, "{} bytes", stream.at());
}

/// The last match of a segment can go on in the zeros behind it. They aren't part of the stream, so the next segment, which begins with
/// zeros here, must not find itself in the tables.
#[test]
fn zeros_after_a_flush() {
    for_all_levels(|level, mut c| {
        for case in 0..if cfg!(miri) { 1 } else { 60 } {
            let mut r = Random::new(case);
            let mut input: Vec<u8> = (0..1000).map(|_| 48 + r.below(64) as u8).collect();
            let known = 3 + r.below(3);
            let end = input[1000 - known..].to_vec();
            input.splice(900..900, [&end[..], &[0; 8][..7 - known], b"Q"].concat());
            let flush = input.len();
            (0..1 + r.below(4)).for_each(|_| input.push(48 + r.below(64) as u8));
            input.extend(vec![0; 8 + r.below(300)]);
            let ends = [flush, input.len()];
            let packed = in_segments(&mut c, &input, &ends, &[], 0, &mut r);
            check(&packed, &input, &format!("level {level}, case {case}"));
        }
    });
}

/// What a finder knows of the zeros behind a segment must not lead to a place in front of the stream. At such a place, the window has
/// the end of the next segment.
#[test]
#[cfg_attr(miri, ignore)]
fn behind_the_first_window() {
    for_all_levels(|level, mut c| {
        for case in 0..if is_best(level) { 5 } else { 100 } {
            let mut r = Random::new(case);
            let mut input: Vec<u8> = (0..70_000).map(|_| 1 + r.below(200) as u8).collect();
            let flush = WINDOW_SIZE + r.below(8);
            input[r.below(8)..30].fill(0);
            // Behind a match, the finders look at each position.
            input[flush - 100..flush].fill(201);
            input[flush - 3 - r.below(6)..flush].fill(0);
            let next = flush + r.below(4);
            input[flush..next].fill(255);
            input[next..][..20].fill(0);
            input[1 << 16..][..8].fill(255);
            let ends = [flush, input.len()];
            let packed = in_segments(&mut c, &input, &ends, &[], 0, &mut r);
            check(&packed, &input, &format!("level {level}, case {case}"));
        }
    });
}

/// Positions in the tables of the fast levels start again when they get too large. That must not make a difference, not even for an
/// input that looks like an empty table.
#[test]
fn positions_start_again() {
    for_all_levels(|level, mut c| {
        if level % ALONE > 3 {
            return;
        }
        let zeros = [0; 600];
        for len in [200, 600] {
            let expected = Compressor::new(level).unwrap().compress_to_vec(Format::Raw, &zeros[..len]);
            for i in 0..if cfg!(miri) { 3 } else { 300 } {
                assert_eq!(
                    c.compress_to_vec(Format::Raw, &zeros[..len]),
                    expected,
                    "level {level}, {len} bytes, time {i}"
                );
            }
        }
    });
}
