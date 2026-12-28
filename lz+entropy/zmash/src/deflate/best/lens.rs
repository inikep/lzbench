//! Codewords whose lengths take fewer bits in the header
use super::*;

/// Costs are in 1/16 bits, and above so many others: whether the length in front of it is another one, and the length itself.
const BIT: u64 = 16;
const COST: u32 = 5;
const NEW: u64 = 16;

/// Neither literals and lengths nor offsets have the last two symbols that their codes have room for.
const LENS: usize = SYMBOLS - 4;
fn symbol(i: usize) -> usize {
    if i < OFFSETS - 2 { i } else { i + 2 }
}

zeroable! {
    #[repr(C)]
    pub(crate) struct Lens {
        /// The counts for which the latest codes are made: those of the block, or the shares of the code space
        pub(super) model: Counts,
        _page: [u32; 1024 - SYMBOLS - 8],
        /// The least that everything up to a symbol takes if it has a certain length, and then the least of those
        pub(super) rows: [[u64; 17]; 512],
    }
}

impl Lens {
    /// Looks for codes with which a block takes few bits together with its header. Returns how many these are, and how many it takes
    /// with the static codes. `best` becomes the counts for which the codes are made: those of the block or, if other codes are better,
    /// the shares of the code space that these have.
    #[inline(always)]
    pub(crate) fn improve(
        &mut self,
        stream: &mut Stream,
        counts: &Counts,
        best: &mut Counts,
        tries: usize,
    ) -> [u64; 2] {
        // A codeword takes `2 * price >> length` for its share of the code space, for literals and lengths and for offsets. These numbers
        // become the right ones for the counts below.
        let (mut prices, mut least) = ([12 * BIT << 15; 2], !0);
        self.model = *counts;
        let fixed = size_with(counts, &stream.constants.table);
        for left in (0..tries).rev() {
            no_unrolling();
            let size = stream.size(counts, &self.model);
            if size < least {
                (least, *best) = (size, self.model);
            }
            // Nothing makes it so much smaller than with the static codes. This saves time in short messages.
            if left == 0 || size - size / 8 > fixed {
                break;
            }
            // If more than all of the code space is in use, it gets dearer.
            for (i, price) in prices.iter_mut().enumerate() {
                no_unrolling();
                *price = *price * sum(&self.model[[0..OFFSETS, OFFSETS..SYMBOLS][i % 2].clone()]) as u64 >> 15;
            }
            // What the header takes depends on the codes, and they depend on that.
            self.find(counts, prices, stream);
        }
        [least, fixed]
    }

    /// Finds the best lengths for these prices of the code space. They become counts that lead to them.
    #[inline(never)]
    fn find(&mut self, counts: &Counts, prices: [u64; 2], stream: &Stream) {
        let Lens { rows, model, .. } = self;
        for i in 0..LENS {
            no_unrolling();
            let symbol = symbol(i);
            let (price, count) = (prices[(symbol >= OFFSETS) as usize], counts[symbol] as u64 * (BIT << COST));
            let [row, next] = &mut rows[i..][..2] else { unreachable!() };
            let least = row[16] >> COST << COST;
            let mut best = !0;
            for (len, to) in next[..16].iter_mut().enumerate() {
                no_unrolling();
                let before = (len as u64).wrapping_sub(1);
                // Repeated lengths have symbols of their own, above all unused ones: 3 / 16 bits, or 12 / 16 for all others.
                let same = (row[len % 16] >> COST << COST) + ((12 << COST) >> (before >> 62 & 2));
                let new = least + stream.len_cost(len) * (BIT << COST) + NEW;
                // Without a codeword, a symbol would take more than everything else.
                let takes = count * (before % (1 << 20) + 1) + (price >> (before % 64) << COST);
                *to = same.min(new) + takes + len as u64;
                best = best.min(*to);
            }
            next[16] = best;
        }
        let mut last = rows[LENS][16];
        for i in (0..LENS).rev() {
            no_unrolling();
            let (symbol, len) = (symbol(i), last as u32 % 16);
            // Whatever the prices are, a symbol that is there gets a codeword.
            let Some(share) = model.get_mut(symbol) else { return };
            *share = ((1 << 14) >> (len.wrapping_sub(1) % 32)).max((counts[symbol] != 0) as u32);
            last = rows[i][if last & NEW != 0 { 16 } else { last as usize % 16 }];
        }
    }
}
