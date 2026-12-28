//! The smallest output: only the size matters here.
//!
//! For each position, [`trees`] find the nearest match of every length. This is done once. Then [`way`] finds the cheapest ways through
//! a part of the input if every symbol has a certain price, for four kinds of prices at once. Everywhere, a way may go on as another one
//! does, for the price of the header of a new block. This is how blocks get their borders, and the next pass has the prices of these
//! blocks. In the first pass, the ways have nothing to do with each other: they begin with different prices, and the blocks that come
//! from it take turns with them. In inputs of up to 4 KB, that goes for the first two passes, and there is only one block in them.
//!
//! Prices come from codes whose lengths take few bits in the header, which [`lens`] finds.
mod lens;
#[cfg(test)]
mod tests;
mod trees;
mod way;

use super::NoSpace;
use super::block::{Matches, Stream};
use super::counts::{Counts, size_with, sum};
use super::tables::*;
use super::tokens::{LENGTHS, OFFSETS};
use crate::common::*;
use crate::mem::Heap;
use lens::Lens;
use trees::Trees;
use way::{WAYS, Way};

/// So many bytes are looked at together, or fewer if there are too many matches. More of them make the output smaller, by 0.02%
/// from 2^18 to 2^19 and from there to 2^20, but the memory is about 50 times as large.
const REGION: usize = 1 << 20;
/// How often it looks for the cheapest way after the first time. The last pass writes the blocks, so this is a multiple of each number of
/// steps that it may take at once.
const PASSES: usize = 6;
/// There is room for the counts of so many blocks. Before the last pass, which writes them one by one, each block has more than such a
/// part of the region.
const BLOCKS: usize = 2048;
/// In the first passes over up to so many bytes, there is only one block, and each way looks for its best codes on its own. Longer inputs
/// have enough blocks for that.
const SHORT: usize = 4096;
/// A symbol that a block doesn't use yet takes so many bits more than with the static codes.
const UNUSED: u32 = 4;

zeroable! {
    #[repr(C)]
    pub(crate) struct Best {
        /// The blocks of a region are at 1 to `count`: where they end, and their counts. In front of them is an empty one.
        count: usize,
        /// The codes of a block are made for these counts. They aren't always its own.
        model: Counts,
        /// The counts for which that was, and how many bits they take. In small inputs, the next ones are often the same.
        known: Counts,
        sizes: [u64; 2],
        /// Here and in the parts, each long list begins at a multiple of 4 KB: on ARM, the shortest code has these places.
        _page: [u32; 1024 - 2 * (SYMBOLS + 8) - 6],
        ends: [u32; BLOCKS],
        counts: [Counts; BLOCKS],
        lens: Lens,
        trees: Trees,
        way: Way,
    }
}

impl Best {
    pub(crate) fn new() -> Option<Heap<Best>> {
        Heap::new()
    }

    /// Compresses a segment with all passes, or with one out of so many.
    #[inline(never)]
    pub(crate) fn compress(&mut self, step: usize, stream: &mut Stream) -> Result<(), NoSpace> {
        let (mut to, input) = (stream.segment.from, stream.segment.input);
        if to == 0 {
            self.trees.roots.fill(0);
            self.trees.position = WINDOW_SIZE as u32;
        }
        loop {
            let from = to;
            to = prof!(search, self.search(input, from));
            if !stream.segment.known {
                let bytes = input.get(from..to).unwrap_or_default();
                // The first pass has one block, but with four kinds of prices.
                self.count = 0;
                while self.count < WAYS {
                    no_unrolling();
                    self.count += 1;
                    self.ends[self.count % BLOCKS] = bytes.len() as u32;
                    start(&mut self.counts[self.count % BLOCKS], bytes, self.count);
                }
                let mut pass = 0;
                while pass <= PASSES {
                    no_unrolling();
                    self.pass(stream, bytes, from, pass)?;
                    pass += step;
                }
            }
            if to == input.len() {
                return Ok(());
            }
        }
    }

    /// Finds the cheapest way through a region with the prices of its blocks. A block begins wherever the prices change, and also after
    /// so many bytes: more in each pass. The last one writes the blocks. In the first one, all blocks have the same size, and inputs of
    /// up to 4 KB are a single block in the first two.
    #[inline(always)]
    fn pass(&mut self, stream: &mut Stream, bytes: &[u8], base: usize, pass: usize) -> Result<(), NoSpace> {
        let (len, last) = (bytes.len(), pass == PASSES);
        // In so many passes, each way goes from the first byte to the last one.
        let alone = if len <= SHORT { 2 } else { 0 };
        let first = pass < alone.max(1);
        // More tries for the prices make short messages hardly any smaller, and nearly all of their time goes into this.
        let tries = 1 << (2 * pass).min(if alone > 0 { 2 } else { 4 });
        let short = len / BLOCKS + 32;
        // Shorter blocks never pay. The encoder would even store some literals at the beginning, where nothing is saved yet.
        let [least, more] = if last { [8, len] } else { [short, short] };
        // The blocks near by have their prices in the ways. If there are fewer, the others still have those of earlier passes, which
        // may be good for a block, too.
        let mut i = self.count + WAYS / 2;
        while i > 0 {
            no_unrolling();
            if i > WAYS / 2 {
                prof!(prices, self.improve(stream, i - WAYS / 2, tries));
            }
            if i <= self.count {
                let part = [i - 1, i].map(|i| self.ends[i % BLOCKS] as usize);
                prof!(path, self.way.find(bytes, part, !first));
            }
            i -= 1;
        }
        let (mut at, mut way) = (0, self.way.first());
        self.count = 0;
        loop {
            no_unrolling();
            self.count += 1;
            let mut to = at + (1 << (9 + 2 * pass - 2 * alone));
            if first {
                way = self.count;
                // Numbers of 64 bits would take more code to divide.
                to = ((way * len) as u32 / (len as u32 / 1024).clamp(4, 32)) as usize;
                if alone > 0 {
                    (at, to) = (0, len);
                }
            }
            let (from, mut matches) = (at, 0);
            let counts = &mut self.counts[self.count % BLOCKS];
            counts.fill(0);
            counts[EOB] = 1;
            loop {
                no_unrolling();
                let end = to.min(len);
                [at, way] = prof!(walk, self.way.walk(bytes, [at, end], way, &mut matches, counts));
                if at >= end || at - from >= least {
                    break;
                }
                to = from + more;
            }
            self.ends[self.count % BLOCKS] = at as u32;
            if last {
                self.improve(stream, self.count, 16);
                let Best { count, sizes, way: Way { found, .. }, .. } = self;
                (found.base, found.count) = (base, matches);
                stream.block(base + at, found, *sizes)?;
                // There may be any number of blocks, and each of them gets the place of the first one.
                *count = 0;
            }
            if at == len && (!first || self.count >= WAYS) {
                return Ok(());
            }
        }
    }

    /// Finds codes for a block, and gives their prices to one of the ways.
    #[inline(never)]
    fn improve(&mut self, stream: &mut Stream, block: usize, tries: usize) {
        let counts = &mut self.counts[block % BLOCKS];
        // Nobody reads the last number.
        counts[SYMBOLS + 7] = tries as u32;
        if *counts != self.known {
            self.known = *counts;
            self.sizes = self.lens.improve(stream, counts, &mut self.model, tries);
        }
        let [size, fixed] = self.sizes;
        // Block 0 is empty, so this is the size of the header. The table has the codewords now, too.
        let mut head = stream.size(&self.counts[0], &self.model) as u32;
        if fixed <= size {
            head = 0;
        }
        // 3 bits say what kind of block it is.
        self.way.set_head(block, head + 3);
        // Behind the symbols are all lengths, minus 3.
        for place in 0..SYMBOLS + 256 {
            no_unrolling();
            let symbol = if place < SYMBOLS { place } else { LENGTHS + length_slot(place - SYMBOLS).0 };
            // The lowest bits of an entry say how long the codeword is, together with the extra bits.
            let mut bits = stream.constants.table[symbol % 512] as u32 % 64;
            if fixed > size {
                bits = if self.model.get(symbol) != Some(&0) {
                    stream.table()[symbol % 512] as u32 % 64
                } else {
                    bits + UNUSED
                };
            }
            self.way.set_price(block, place, symbol, bits);
        }
    }
}

/// The counts that a way begins with: those of the bytes, and of the matches that would come with them, for each of their symbols a
/// quarter of the bytes, or a 32nd, a 256th, or a 2048th.
#[inline(always)]
fn start(counts: &mut Counts, bytes: &[u8], way: usize) {
    let some = (bytes.len() >> (3 * way - 1)) as u32 + 1;
    for (symbol, count) in counts[..SYMBOLS].iter_mut().enumerate() {
        no_unrolling();
        *count = if symbol > EOB { some } else { 1 };
    }
    for &byte in bytes {
        no_unrolling();
        counts[byte as usize] += 1;
    }
}
