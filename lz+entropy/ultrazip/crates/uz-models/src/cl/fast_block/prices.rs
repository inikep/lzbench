//! Prices for a parse that weighs literals against matches: what the blocks before say each of
//! them takes, in 1/256 of a bit.

use super::super::rans::log2_q12;
use super::huff::entropy;
use super::seq::SeqStats;
use super::{Encoder, Packed, CLASSES};

/// One bit.
pub(in super::super) const BIT: u32 = 256;
/// Bytes of a match with a price, and one more.
pub(in super::super) const LENGTHS: usize = 32;
/// Numbers of literals with a price of their own. Behind the last one, one more takes nothing.
const RUNS: usize = 64;

pub(in super::super) struct Prices {
    /// How often each literal came, by the class of the one before. Older blocks count less.
    lits: [[u32; 256]; CLASSES],
    seqs: SeqStats,
    /// No block came yet in this chunk.
    first: bool,

    /// Of a literal, by the class of the one before.
    lit: [[u32; 256]; CLASSES],
    /// Of one more literal behind so many. It can be less than nothing: this wraps around.
    one_more: [u32; RUNS],
    /// What the literals of a sequence add when it repeats an offset. This wraps around too.
    run_again: [u32; RUNS],
    /// Of a match of so many bytes, with a new offset and with a repeated one: in the high half,
    /// above the length.
    len: [[u64; LENGTHS]; 2],
    /// By the code in [`Packed`]. New ones have the price of a sequence without literals added.
    offset: [u32; 256],
}

impl Prices {
    pub(in super::super) fn new() -> Box<Self> {
        Box::new(Self {
            lits: [[0; 256]; CLASSES],
            seqs: SeqStats::new(),
            first: true,
            lit: [[0; 256]; CLASSES],
            one_more: [0; RUNS],
            run_again: [0; RUNS],
            len: [[0; LENGTHS]; 2],
            offset: [0; 256],
        })
    }

    /// Forgets all blocks, at the start of a chunk.
    pub(in super::super) fn forget(&mut self) {
        self.first = true;
        self.seqs = SeqStats::new();
    }

    /// Makes the prices for the block `raw`. The first one of a chunk counts all its bytes as
    /// literals.
    pub(in super::super) fn prepare(&mut self, raw: &[u8]) {
        if self.first {
            self.lits = [[0; 256]; CLASSES];
            self.count_literals(raw);
            self.first = false;
        }

        let bits = |count: u32| log2_q12(count) >> 4;
        let mut all = [1u32; 256];
        for row in &self.lits {
            all.iter_mut().zip(row).for_each(|(all, count)| *all += count);
        }
        let total = u64::from(all.iter().sum::<u32>());
        // Each class gets 32 literals more, shared out as all of them are.
        const MORE: u32 = 32;
        let share = all.map(|count| ((u64::from(BIT * MORE) * u64::from(count) / total) as u32).max(1));
        for (row, prices) in self.lits.iter().zip(&mut self.lit) {
            let sum = bits(BIT * (row.iter().sum::<u32>() + MORE));
            for ((price, count), share) in prices.iter_mut().zip(row).zip(share) {
                *price = sum.saturating_sub(bits(BIT * count + share)).clamp(BIT / 2, 14 * BIT);
            }
        }

        let mut run = [[0; RUNS]; 2];
        let mut len = [[0; LENGTHS]; 2];
        self.seqs.prices(&mut run, &mut len, &mut self.offset);
        // Literals are paid one by one as those of a new offset, and the price of none of them
        // with the offset: a repeated one makes up for the difference.
        let [new, again] = run;
        for i in 0..RUNS {
            self.one_more[i] = new[(i + 1).min(RUNS - 1)].wrapping_sub(new[i]);
            self.run_again[i] = again[i].wrapping_sub(new[i]).wrapping_add(new[0]);
        }
        self.offset[4..].iter_mut().for_each(|price| *price += new[0]);
        self.len = len.map(|row| core::array::from_fn(|l| u64::from(row[l]) << 32 | l as u64));
    }

    /// Counts what the parse of the last block, still in `coder`, has.
    pub(in super::super) fn learn(&mut self, coder: &Encoder) {
        self.learn_literals(&coder.lits);
        self.seqs.learn(&coder.seqs);
    }

    /// Counts the literals of a block that has nothing else.
    pub(in super::super) fn learn_literals(&mut self, lits: &[u8]) {
        self.lits.as_flattened_mut().iter_mut().for_each(|count| *count /= 4);
        self.count_literals(lits);
    }

    /// Bytes that `raw` takes about as literals, by the class of the byte before: from one line of
    /// 32 bytes in every 512.
    pub(in super::super) fn literals_size(raw: &[u8]) -> usize {
        let mut counts = [[0u32; 256]; CLASSES];
        let mut n = 0u64;
        for line in raw.chunks(512) {
            let line = &line[..line.len().min(33)];
            for pair in line.windows(2) {
                counts[usize::from(pair[0] >> 5)][usize::from(pair[1])] += 1;
            }
            n += line.len() as u64 - 1;
        }
        let bytes = counts.iter().map(entropy).sum::<u64>() >> 15;
        (bytes * raw.len() as u64).checked_div(n).map_or(raw.len(), |size| size as usize)
    }

    fn count_literals(&mut self, lits: &[u8]) {
        let mut before = 0;
        for &lit in lits {
            self.lits[usize::from(before >> 5)][usize::from(lit)] += 1;
            before = lit;
        }
    }

    /// Of `lit` behind the byte `before`, as one more behind `run` literals. Wraps around.
    // The coder goes by the literal before, which is another byte behind a match. To follow it
    // takes 2 % more time, and 0.07 % off the size.
    #[inline(always)]
    pub(in super::super) fn literal(&self, lit: u8, before: u8, run: usize) -> u32 {
        self.lit[usize::from(before >> 5)][usize::from(lit)].wrapping_add(self.one_more[run.min(RUNS - 1)])
    }

    /// Of the offset `off`.
    #[inline(always)]
    pub(in super::super) fn new_offset(&self, off: u32) -> u32 {
        self.offset[usize::from((Packed::new_offset(off) >> 16) as u8)]
    }

    /// Of the repeated offset number `which`, behind `run` literals. Wraps around.
    #[inline(always)]
    pub(in super::super) fn again(&self, which: u32, run: usize) -> u32 {
        self.offset[usize::from((Packed::again(which, run) >> 16) as u8)]
            .wrapping_add(self.run_again[run.min(RUNS - 1)])
    }

    /// Of match lengths, for repeated offsets or for new ones.
    #[inline(always)]
    pub(in super::super) fn lengths(&self, again: bool) -> &[u64; LENGTHS] {
        &self.len[usize::from(again)]
    }
}
