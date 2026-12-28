//! Ways in registers with 32 bits
use super::*;

zeroable! {
    /// A way from a position to the end of its part
    #[derive(Clone, Copy)]
    pub(super) struct Way {
        /// What it costs in bits << 8 | 256 - the length of the match at its start, or 0 for literals. So the smaller number is the
        /// better way: if two cost the same, that's the one with literals, and then the longest match.
        cost: Price,
        /// Where the match comes from: minus the offset, modulo 1 << 16. Or how many literals there are at the start
        back: u32,
    }
}
/// What a step of a way adds to its cost
pub(super) type Price = u32;
pub(super) const BIT: Price = 1 << 8;
/// The bits for the cost
const COST: Price = BIT.wrapping_neg();
/// No match. That's worse than any way, and stays so if it gets longer.
pub(super) const NONE: Way = Way { cost: COST, back: 0 };
pub(super) const LITERAL: Price = 0;
/// With one byte more in front, a match has the same offset.
pub(super) const FRONT: Price = 0;

/// What a match with so many bytes costs
pub(super) fn price(bits: u32, len: usize) -> Price {
    bits * BIT | (len as u8).wrapping_neg() as Price
}

/// A way that begins with a match from `back` places behind it, modulo 1 << 16
#[inline(always)]
pub(super) fn new(cost: Price, _: usize, back: usize) -> Way {
    Way { cost, back: back as u16 as u32 }
}

/// A way that costs so much more
#[inline(always)]
pub(super) fn add(way: Way, price: Price) -> Way {
    Way { cost: way.cost.wrapping_add(price), ..way }
}

/// How many literals there are at the start of a way
#[inline(always)]
pub(super) fn literals(way: Way) -> usize {
    pick(way.cost as u8 == 0, way.back as usize, 0)
}

/// How many bytes the match has at the start of a way, and its offset
#[inline(always)]
pub(super) fn read(way: Way, _: usize) -> (usize, usize) {
    ((way.cost as u8).wrapping_neg() as usize, way.back.wrapping_neg() as usize % PLACES)
}

impl Work {
    /// Finds the cheapest way from each position of a part to its end.
    #[inline(never)]
    pub(super) fn find(&self, window: &Window, part: &mut Part) {
        let mut lane = part.lane();
        for i in (0..(part.to - part.from).min(LIST)).rev() {
            no_unrolling();
            lane.go_on(self, window, part, i);
        }
    }
}

impl Lane {
    /// Goes to the position in front, which has the number `i` in its part.
    #[inline(always)]
    fn go_on(&mut self, work: &Work, window: &Window, part: &mut Part, i: usize) {
        let ways: &mut [Way; 257] = part.ways[i % LIST..].first_chunk_mut().unwrap();
        let price = |cost: Price, more: usize| work.length[more + (cost as u8).wrapping_neg() as usize];
        let change = |cost: Price, more: usize| cost.wrapping_add(price(cost, more)).wrapping_sub(price(cost, 1));
        let Way { mut cost, mut back } = self.last;
        let byte = window[(part.from + i) % PLACES];
        // The last match, with one byte more
        let there = window[(part.from + i + back as usize) % PLACES];
        cost = pick(there == byte, change(cost, 2), NONE.cost);
        let all = |cost: Price| cost.wrapping_add(ways[(cost as u8).wrapping_neg() as usize].cost & COST);
        let own = ways[0].cost;
        // The match behind this one can often begin where this one has its last byte.
        let (own, shorter) = (all(own), all(change(own, 0)));
        let own = pick(shorter < own, shorter, own);
        // If both cost the same and are as long, it's the one from farther away, as in `wide.rs`.
        let better = (own < cost) | ((own == cost) & (ways[0].back < back));
        (cost, back) = (pick(better, own, cost), pick(better, ways[0].back, back));
        self.last = Way { cost, back };
        let literal = self.next.cost.wrapping_add(work.literal[byte as usize]);
        let (is_match, literals) = (cost < literal, self.next.back + 1);
        ways[0] = Way { cost: pick(is_match, cost, literal), back: pick(is_match, back, literals) };
        self.next = Way { cost: pick(is_match, cost & COST, literal), back: pick(is_match, 0, literals) };
    }
}
