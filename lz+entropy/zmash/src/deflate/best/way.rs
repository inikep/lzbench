//! The cheapest ways through a part of the input, for many kinds of prices at once
use super::*;
use core::hint::black_box;

/// So many ways are looked for at once. Their costs fit into one register of nearly all CPUs with SIMD.
pub(super) const WAYS: usize = 4;
type Row = [u32; WAYS];

/// The most options that a region can have
pub(super) const OPTIONS: usize = 8 * REGION;
const LIST: usize = REGION / 2;

/// A number is a cost in bits, and below it a step: the place that it leads to, modulo [`PLACES`], and above that the symbol of
/// the offset. The last place, with the number of a way instead of the symbol, means that a block begins which has this way's prices.
const PLACES: usize = 512;
const SYMBOL: u32 = 9;
const COST: u32 = SYMBOL + 5;
/// Literals don't have an offset. No symbol has this number.
const NONE: u32 = 30;
/// Costs are sums that wrap around, so only their differences count. Costs near by are less than this apart from each other.
const QUARTER: u32 = 1 << 30;
/// The bits of a cost
const ALL: u32 = !0 << COST;
/// Behind the end of a region, where costs begin with 0, there are only these: more than all others near by, but not so much that the
/// sum with a price would be too large.
const FAR: u32 = 0x3c3c_3c3c;
const LEVELS: usize = 8;

zeroable! {
    #[repr(C)]
    pub(super) struct Way {
        /// What it costs to begin a block with the prices of each way
        heads: Row,
        /// The way with which the next block begins at the position that was the last one to be done
        next: u32,
        _page: [u32; 1019],
        /// The price of each symbol with its extra bits, for each way. Behind them are those of all lengths.
        prices: [Row; 1024],
        /// The least cost among the next 1, 2, 4, 8, 16 and 32 places
        least: [[Row; LEVELS]; PLACES],
        /// Where the options of each position end in the list of all. An option is for one offset (minus 1, in the lowest 15 bits, and
        /// its symbol above) and for 2^n lengths with the same symbol: the first one minus 3 at the top, and n below it.
        pub(super) ends: [u32; REGION],
        /// The cheapest step from each position
        pub(super) steps: [[u16; WAYS]; REGION],
        pub(super) options: [u32; OPTIONS],
        /// The matches of a block
        pub(super) found: Matches<[u32; 3 * LIST]>,
    }
}

/// The less one of two costs near by. All CPUs with SIMD have this maximum.
#[inline(always)]
fn less(a: u32, b: u32) -> u32 {
    a.wrapping_sub((a.wrapping_sub(b) as i32).max(0) as u32)
}

/// Does the same for all ways
#[inline(always)]
fn each(a: Row, b: Row, f: impl Fn(u32, u32) -> u32) -> Row {
    core::array::from_fn(|k| f(a[k], b[k]))
}

impl Way {
    /// Sets how many bits a symbol takes in a block that has the prices of a way.
    #[inline(always)]
    pub(super) fn set_price(&mut self, way: usize, place: usize, symbol: usize, bits: u32) {
        let step = if symbol < EOB { NONE } else { symbol.saturating_sub(OFFSETS) as u32 };
        self.prices[place % 1024][way % WAYS] = bits << COST | step << SYMBOL;
    }

    /// Sets how many bits a block begins with if it has the prices of a way: at least one, or a way could lead to itself.
    #[inline(always)]
    pub(super) fn set_head(&mut self, way: usize, bits: u32) {
        self.heads[way % WAYS] = bits << COST | (way as u32 % WAYS as u32) << SYMBOL;
    }

    /// The way with which the first block begins
    #[inline(always)]
    pub(super) fn first(&self) -> usize {
        (self.next >> SYMBOL) as usize % WAYS
    }

    /// All ways end here.
    #[inline(always)]
    fn end_at(&mut self, to: usize) {
        // Matches may be longer than a region that ends before the input does. Such a region isn't that small.
        if to > PLACES {
            for row in self.least.as_flattened_mut() {
                no_unrolling();
                *row = [FAR; WAYS];
            }
        }
        self.least[to % PLACES][0] = [(to % PLACES) as u32; WAYS];
    }

    /// Finds the cheapest ways through a part of a region if those from its end on are known. If `blocks` is set, another block can
    /// begin everywhere, and otherwise, the ways have nothing to do with each other. Compilers turn what is done for all ways into a few
    /// SIMD instructions.
    #[inline(never)]
    pub(super) fn find(&mut self, bytes: &[u8], [from, end]: [usize; 2], blocks: bool) {
        if from < end && end == bytes.len() {
            self.end_at(end);
        }
        let Way { prices, heads, least, steps, ends, options, .. } = self;
        // The compiler shouldn't write down all rounds of the inner loop.
        let levels = black_box(6);
        for at in (from..end).rev() {
            no_unrolling();
            let [name, before] = [at, at + 1].map(|at| at % PLACES);
            let literal = bytes.get(at).copied().unwrap_or(0) as usize;
            // This number only has to be larger than all others. It comes from as far away as they do, and the cost of the next position is
            // only used behind the loop, so that the CPU can already go through the options before it has that cost.
            let mut shorter = least[(at + MIN_MATCH).min(end) % PLACES][0].map(|cost| cost.wrapping_add(QUARTER));
            let mut cost = shorter;
            let [from, to] = [at.wrapping_sub(1), at].map(|at| ends[at % REGION]);
            for i in from..to {
                no_unrolling();
                let option = options[i as usize % OPTIONS] as usize;
                let place = least.as_flattened()[((at + MIN_MATCH) * LEVELS + (option >> 20)) % (PLACES * LEVELS)];
                let [len, offset] = [SYMBOLS + (option >> 23), OFFSETS + (option >> 15) % 32].map(|i| prices[i % 1024]);
                shorter = each(shorter, each(place, len, u32::wrapping_add), less);
                cost = each(cost, each(shorter, offset, u32::wrapping_add), less);
            }
            cost = each(cost, each(least[before][0], prices[literal], u32::wrapping_add), less);
            // What it costs to begin a block here
            let [a, b, c, d] = each(cost, *heads, |cost, head| (cost & ALL).wrapping_add(head));
            let next = less(less(a, b), less(c, d)).wrapping_add(name as u32);
            self.next = next;
            if blocks {
                cost = each(cost, [next; WAYS], less);
            }
            for k in 0..WAYS {
                steps[at % REGION][k] = cost[k] as u16;
            }
            cost = cost.map(|cost| cost & ALL | name as u32);
            for i in 0..levels {
                no_unrolling();
                least[name][i % LEVELS] = cost;
                cost = each(cost, least[(at + (1 << (i % LEVELS))) % PLACES][i % LEVELS], less);
            }
        }
    }

    /// Goes on along a way up to where the next block begins, or until it is at `to` or behind it. Counts the symbols, and lists the
    /// matches. Returns where that is, and with which way it goes on there.
    #[inline(always)]
    pub(super) fn walk(
        &mut self,
        bytes: &[u8],
        [mut at, to]: [usize; 2],
        way: usize,
        matches: &mut usize,
        counts: &mut Counts,
    ) -> [usize; 2] {
        while at < to {
            no_unrolling();
            let step = self.steps[at % REGION][way % WAYS] as usize;
            let (len, symbol) = (step.wrapping_sub(at) % PLACES, (step >> SYMBOL) % 32);
            if len == 0 {
                return [at, symbol];
            }
            let mut code = bytes.get(at).copied().unwrap_or(0) as usize;
            if len > 1 {
                code = LENGTHS + length_slot(len.wrapping_sub(MIN_MATCH)).0;
                let mut option = self.ends[at % REGION];
                // Only one of the matches has an offset with this symbol.
                let offset = loop {
                    no_unrolling();
                    option = option.wrapping_sub(1);
                    let option = self.options[option as usize % OPTIONS];
                    if (option >> 15) as usize % 32 == symbol {
                        break option % WINDOW_SIZE as u32 + 1;
                    }
                };
                *matches += 1;
                let place = *matches % LIST;
                let [starts, ends, offsets] = self.found.parts::<LIST>();
                (starts[place], ends[place], offsets[place]) = (at as u32, (at + len) as u32, offset);
                counts[OFFSETS + symbol] += 1;
            }
            // All symbols are smaller, but the compiler doesn't know that.
            counts[code.min(SYMBOLS)] += 1;
            at += len;
        }
        [at, way]
    }
}
