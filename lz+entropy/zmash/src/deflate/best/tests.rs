//! Compares the search and the ways with simple versions of them.
use super::*;
use crate::deflate::tests::{Random, check, random_case};
use crate::deflate::{BEST, Compressor, Flush, Format, StreamCompressor, compress_bound};
use crate::mem::{Junk, spoil};
use std::vec;
use std::vec::Vec;

impl Best {
    /// Puts junk into all that an earlier stream may have changed. Some entries always stay 0: the empty block in front of the
    /// first one, the first row of lengths, and what is behind the symbols of all counts, except for the last number there.
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        assert_eq!((self.ends[0], self.lens.rows[0]), (0, [0; 17]));
        assert!(self.counts[0].iter().all(|&n| n == 0));
        assert!(
            self.counts.iter().chain([&self.model, &self.lens.model]).all(|counts| counts[SYMBOLS..][..7] == [0; 7])
        );
        spoil(self, junk);
        (self.ends[0], self.lens.rows[0]) = (0, [0; 17]);
        self.counts[0].fill(0);
        let all = self.counts.iter_mut().chain([&mut self.model, &mut self.lens.model]);
        all.for_each(|counts| counts[SYMBOLS..][..7].fill(0));
    }
}

fn cases() -> impl Iterator<Item = (u64, Vec<u8>)> {
    let (seeds, most) = if cfg!(miri) { (2, 300) } else { (60, usize::MAX) };
    let case = move |seed| (seed, random_case(seed).input.into_iter().take(most).collect());
    (1..=seeds).map(case).filter(|c: &(u64, Vec<u8>)| !c.1.is_empty())
}

fn same(input: &[u8], at: usize, offset: usize) -> usize {
    (at..input.len().min(at + MAX_MATCH)).take_while(|&i| input[i] == input[i - offset]).count()
}

/// The symbol of a length
fn symbol(len: usize) -> usize {
    LENGTHS + length_slot(len - MIN_MATCH).0
}

/// The options of a position: the lengths that each one adds, and its offset. It also has those of all options before it.
fn options(best: &Best, at: usize) -> Vec<([usize; 2], usize)> {
    let [from, to] = [at.wrapping_sub(1), at].map(|at| best.way.ends[at % REGION] as usize);
    best.way.options[from..to]
        .iter()
        .map(|&option| {
            let (first, offset) = ((option >> 23) as usize + MIN_MATCH, option as usize % WINDOW_SIZE + 1);
            let last = first + (1 << ((option >> 20) % 8)) - 1;
            assert_eq!((option >> 15) as usize % 32, offset_symbol(offset as u32 - 1));
            assert!((first..=last).all(|len| symbol(len) == symbol(first)));
            ([first, last], offset)
        })
        .collect()
}

/// Every position gets the nearest match of every length, or at least of the larger ones if there is a long one.
#[test]
fn nearest_matches() {
    let mut best = Best::new().unwrap();
    for (seed, input) in cases() {
        best.trees.roots.fill(0);
        best.trees.position = WINDOW_SIZE as u32;
        let mut from = 0;
        while from < input.len() {
            let to = best.search(&input, from);
            for at in from..to {
                if !at.is_multiple_of(if cfg!(miri) { 29 } else { 97 }) && (cfg!(miri) || at + 300 < input.len()) {
                    continue;
                }
                let found = options(&best, at - from);
                let mut most = MIN_MATCH - 1;
                for options in found.chunk_by(|a, b| a.1 == b.1) {
                    // A match has options for all symbols down to that of the match before it, and for its own length.
                    let len = same(&input, at, options[0].1);
                    let right = options[0].0[1] == len
                        && options.windows(2).all(|pair| symbol(pair[1].0[1] + 1) == symbol(pair[0].0[0]))
                        && (most < MIN_MATCH || symbol(options.last().unwrap().0[0]) <= symbol(len.min(most + 1)));
                    assert!(right && len >= most, "seed {seed}, position {at}: {len} in {found:?}");
                    most = len;
                }
                let least = found.iter().map(|option| option.0[0]).min().unwrap_or(MIN_MATCH);
                let mut longest = least - 1;
                for offset in 1..=at.min(WINDOW_SIZE) {
                    let len = same(&input, at, offset);
                    if len > longest {
                        // It could be another one that takes as many bits.
                        let symbol = |offset: usize| offset_symbol(offset as u32 - 1);
                        let near =
                            |option: &([usize; 2], usize)| option.0[1] >= len && symbol(option.1) <= symbol(offset);
                        assert!(found.iter().any(near), "seed {seed}, position {at}: {len}, {offset} in {found:?}");
                        longest = len;
                    }
                }
            }
            from = to;
        }
    }
}

/// Positions are numbers of 32 bits, so they wrap around in streams of more than 4 GB. There, too, the matches of each position come in
/// the order of their offsets, and none is shorter than the one before it.
#[test]
fn positions_wrap_around() {
    let mut best = Best::new().unwrap();
    let mut random = Random::new(11);
    for _ in 0..if cfg!(miri) { 1 } else { 60 } {
        let (words, before) = (3 + random.below(300), 1 + random.below(1000));
        let words: Vec<u32> = (0..words).map(|_| random.next() as u32).collect();
        let mut input = Vec::new();
        while input.len() < before + if cfg!(miri) { 1000 } else { 10_000 } {
            let word = words[random.below(words.len())];
            input.extend((0..1 + word % 7).map(|i| b'a' + (word >> (4 * i + 4)) as u8 % 4));
        }
        best.trees.roots.fill(0);
        best.trees.position = 0u32.wrapping_sub(before as u32);
        assert_eq!(best.search(&input, 0), input.len());
        for at in 0..input.len() {
            let found = options(&best, at);
            let grow = |pair: &[([usize; 2], usize)]| {
                let [(lens, offset), (next_lens, next)] = [pair[0], pair[1]];
                offset < next && lens[1] <= next_lens[1] || offset == next && lens[0] > next_lens[1]
            };
            assert!(found.windows(2).all(grow), "position {at} of {before} before the first one: {found:?}");
            assert!(found.iter().all(|&(lens, offset)| lens[1] <= same(&input, at, offset)));
        }
    }
}

/// Finds the ways of a small input with some prices, and compares their costs with those of a simple version that tries everything.
#[test]
fn cheapest_ways() {
    let mut best = Best::new().unwrap();
    let mut random = Random::new(7);
    for (seed, input) in cases().filter(|c| c.1.len() < 5000) {
        best.trees.roots.fill(0);
        best.trees.position = WINDOW_SIZE as u32;
        assert_eq!(best.search(&input, 0), input.len());
        let (mut prices, mut heads) = (vec![[0; WAYS]; SYMBOLS], [0; WAYS]);
        for k in 0..WAYS {
            for symbol in 0..SYMBOLS {
                prices[symbol][k] = 1 + random.below(30) as u32;
                best.way.set_price(k, symbol, symbol, prices[symbol][k]);
            }
            for len in MIN_MATCH..=MAX_MATCH {
                best.way.set_price(k, SYMBOLS + len - MIN_MATCH, symbol(len), prices[symbol(len)][k]);
            }
            heads[k] = 1 + random.below(500) as u32;
            best.way.set_head(k, heads[k]);
        }
        for blocks in [false, true] {
            // The least costs from each position to the end
            let mut costs = vec![[0u32; WAYS]; input.len() + 1];
            for at in (0..input.len()).rev() {
                let found = options(&best, at);
                for k in 0..WAYS {
                    let mut least = costs[at + 1][k] + prices[input[at] as usize][k];
                    // Each length also goes with the offsets of all options behind its own.
                    let mut price = u32::MAX;
                    for &([first, last], offset) in found.iter().rev() {
                        price = price.min(prices[OFFSETS + offset_symbol(offset as u32 - 1)][k]);
                        let rest = costs[at + first..=at + last].iter().map(|cost| cost[k]).min().unwrap();
                        least = least.min(rest + prices[symbol(first)][k] + price);
                    }
                    costs[at][k] = least;
                }
                if blocks {
                    let next = (0..WAYS).map(|k| costs[at][k] + heads[k]).min().unwrap();
                    costs[at] = costs[at].map(|cost| cost.min(next));
                }
            }
            // It can also be done in parts.
            let some = random.below(input.len() + 1);
            best.way.find(&input, [some, input.len()], blocks);
            best.way.find(&input, [0, some], blocks);
            for k in 0..WAYS {
                let (mut at, mut way, mut cost) = (0, k, 0);
                while at < input.len() {
                    let step = best.way.steps[at][way] as usize;
                    let (len, next) = (step.wrapping_sub(at) % 512, (step >> 9) % 32);
                    if len == 0 {
                        assert!(blocks && next != way);
                        (way, cost) = (next, cost + heads[next]);
                    } else if len == 1 {
                        cost += prices[input[at] as usize][way];
                    } else {
                        cost += prices[symbol(len)][way] + prices[OFFSETS + next][way];
                    }
                    at += len;
                }
                assert_eq!((at, cost), (input.len(), costs[0][k]), "seed {seed}, way {k}, blocks {blocks}");
            }
        }
    }
}

/// A megabyte with hardly any matches in which small bytes are more common: that's one block, with more literals than the
/// encoder can count at once.
#[test]
fn many_literals() {
    let (mut random, size) = (Random::new(5), if cfg!(miri) { 300 } else { 1 << 20 });
    let input: Vec<u8> = (0..size).map(|_| (random.below(256) * random.below(256) >> 8) as u8).collect();
    let mut out = vec![0; compress_bound(Format::Raw, size)];
    let n = Compressor::new(BEST).unwrap().compress(Format::Raw, &input, &mut out).unwrap();
    check(&out[..n], &input, "literals");
    assert!(cfg!(miri) || n < size / 16 * 15, "{n} bytes");
}

/// One region that is as long as possible, and one with as many matches as there is room for. What the first one ends with comes
/// again at the start of the next one.
#[test]
fn regions() {
    if cfg!(miri) {
        return;
    }
    const COPIED: usize = 20_000;
    let mut random = Random::new(3);
    let mut some = |n: usize, symbols: usize| -> Vec<u8> { (0..n).map(|_| random.below(symbols) as u8).collect() };
    let mut input = some(REGION, 64);
    input.extend_from_within(REGION - COPIED..);
    // Copies of what is near by give each position several long matches.
    while input.len() < 2 * REGION + COPIED {
        let from = input.len() - 1 - random.below(1000);
        input.extend_from_within(from..from + 1 + random.below(input.len() - from).min(random.below(200)));
    }
    let mut best = Best::new().unwrap();
    best.trees.position = WINDOW_SIZE as u32;
    assert_eq!(best.search(&input, 0), REGION);
    let end = best.search(&input, REGION);
    assert!(end < input.len() && best.way.ends[end - REGION - 1] as usize > way::OPTIONS - MAX_MATCH, "{end}");
    let mut out = vec![0; compress_bound(Format::Raw, input.len())];
    let mut size = |input: &[u8]| {
        let n = Compressor::new(BEST).unwrap().compress(Format::Raw, input, &mut out).unwrap();
        check(&out[..n], input, "regions");
        n
    };
    let [all, first, others] = [&input[..], &input[..REGION], &input[REGION + COPIED..]].map(&mut size);
    assert!(all < first + others + COPIED / 50, "{all} bytes instead of {first} + {others}");
}

/// A copy can be as far away as offsets go, in the input and in a dictionary.
#[test]
fn largest_offset() {
    let mut random = Random::new(1);
    let part: Vec<u8> = (0..WINDOW_SIZE).map(|_| random.below(256) as u8).collect();
    if !cfg!(miri) {
        let (input, mut out) = (part.repeat(3), vec![0; 4 * WINDOW_SIZE]);
        let n = Compressor::new(BEST).unwrap().compress(Format::Raw, &input, &mut out).unwrap();
        check(&out[..n], &input, "copies");
        assert!(n < WINDOW_SIZE + 500, "{n} bytes");
    }
    // A dictionary only has to be searched, and Miri can do that.
    let mut out = [0; 100];
    let mut c = StreamCompressor::new(BEST, Format::Raw).unwrap();
    c.reset_with_dictionary(Format::Raw, &part);
    let n = c.compress(&part[..300], &mut out, Flush::Finish).unwrap().written;
    // For the decoder, it is a stored block in front.
    let packed = [&[0, 0, 0x80, 0xff, 0x7f], &part[..], &out[..n]].concat();
    check(&packed, &[&part, &part[..300]].concat(), "a copy from a dictionary");
    assert!(n < 12, "{n} bytes for a copy from a dictionary");
}
