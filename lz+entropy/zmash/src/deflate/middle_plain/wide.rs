//! Ways in registers with 64 bits
use super::*;

/// A way from a position to the end of its part: what it costs in bits << 40 | 256 - the length of the match at its start << 32 | where
/// that comes from in the window, less 1 << 16 | how many bytes it has. So the smaller number is the better way, and one byte more in
/// front is an addition. A way that starts with literals has their number instead of the place, and otherwise 0. So it's better than
/// one that starts with a match and costs as much. Among those, the longest match is the best one, and then the one from farther away.
pub(super) type Way = u64;
/// What a step of a way adds to it
pub(super) type Price = u64;
pub(super) const BIT: Price = 1 << 40;
/// The bits for the cost
const COST: Price = BIT.wrapping_neg();
/// No match. That's worse than any way, and stays so if it gets longer.
pub(super) const NONE: Way = COST;
/// One literal more
pub(super) const LITERAL: Price = 1 << 16;
/// With one byte more in front, a match also comes from one place less in the window.
pub(super) const FRONT: Price = 1 << 16;

/// What a match with so many bytes costs
pub(super) fn price(bits: u32, len: usize) -> Price {
    bits as Price * BIT + ((256 - len as Price) << 32) + len as Price
}

/// A way that begins with a match from this place in the window
#[inline(always)]
pub(super) fn new(price: Price, place: usize, _: usize) -> Way {
    price + ((place as u16 as Way) << 16)
}

/// A way that costs so much more
#[inline(always)]
pub(super) fn add(way: Way, price: Price) -> Way {
    way.wrapping_add(price)
}

/// How many literals there are at the start of a way
#[inline(always)]
pub(super) fn literals(way: Way) -> usize {
    pick(way as u8 == 0, way as u32 as usize >> 16, 0)
}

/// How many bytes the match has at the start of a way, and its offset
#[inline(always)]
pub(super) fn read(way: Way, at: usize) -> (usize, usize) {
    (way as u8 as usize, at.wrapping_sub((way as u32 >> 16) as usize + 1) % PLACES)
}

impl Work {
    /// Finds the cheapest way from each position of a part to its end.
    #[inline(never)]
    pub(super) fn find(&self, window: &Window, part: &mut Part) {
        let (text, mut lane) = (text(window, part.from), part.lane());
        for i in (0..(part.to - part.from).min(LIST)).rev() {
            no_unrolling();
            lane.go_on(self, window, text, &mut part.ways, i);
        }
    }
}

impl Lane {
    /// Goes to the position in front, which has the number `i` in its part.
    #[inline(always)]
    fn go_on(&mut self, work: &Work, window: &Window, text: &[u8; LIST + 8], ways: &mut [Way; LIST + 256], i: usize) {
        let i = i % LIST;
        let byte = text[i];
        let price = |way: Way, more: usize| work.length[more + way as u8 as usize];
        let change = |way: Way, more: usize| way.wrapping_add(price(way, more)).wrapping_sub(price(way, 1));
        // The last match, with one byte more
        let there = window[(self.last as u32 >> 16) as usize];
        self.last = pick(there == byte, change(self.last, 2).wrapping_sub(FRONT), NONE);
        let better = |a: Way, b: Way| pick(a < b, a, b);
        let own = ways[i];
        // The match behind this one can often begin where this one has its last byte.
        let shorter = change(own, 0);
        let all = |way: Way| way.wrapping_add(ways[i + way as u8 as usize] & COST);
        self.last = better(better(self.last, all(own)), all(shorter));
        let (last, literal) = (self.last, self.next.wrapping_add(work.literal[byte as usize]));
        let is_match = last < literal;
        ways[i] = pick(is_match, last, literal);
        self.next = pick(is_match, last & COST, literal);
    }
}
