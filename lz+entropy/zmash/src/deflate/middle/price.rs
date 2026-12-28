//! What literals and matches cost, in bits
//!
//! The path wants to know how much better than the average each way is. So a step of n bytes is worth n times the average
//! cost of a byte, less its own cost. Most of that is known in advance: only what a literal and an offset cost depends on
//! the position.
use super::find::*;
use super::simd::*;
use super::*;

/// Stands for 0 where numbers can be negative
pub(super) const NOTHING: u8 = 16;

zeroable! {
    #[repr(C)] // What comes first needs less code.
    pub(super) struct Prices {
        /// The loss of a literal without its price, compared to the best step
        no_literal: u8,
        /// What a match loses with only its first 3 to 8 bytes, without its offset. For each of these, there are 8 numbers for how
        /// many it has - 2: if there aren't enough, it loses everything.
        pub(super) loss: [[u8; 8]; 6],
        /// What a match of [`LONG`] bytes or more costs without its offset, compared to the best step
        pub(super) long: u8,
        /// What one byte more in front of a match is worth, for each length - 1 with it, plus [`NOTHING`]
        pub(super) more: [u8; 16],
        /// The gain of the best step
        pub(super) best: u8,
        /// What a byte costs on average, but not more than 4 bits: then gains can't get too large for their type.
        pub(super) average: u8,
        /// How much more it is
        pub(super) above: u8,
        /// Which look-ups are the best ones: a number for [`Effort`]
        pub(super) effort: u8,
        /// The price of each offset symbol with its extra bits
        offset: [u8; 32],
        /// The price of each literal, which is less than 16: the upper half of a byte is for one that is 128 more
        literal: [u8; 128],
    }
}

impl Prices {
    /// What everything has cost lately. If the data isn't known yet, that says little about the look-ups that it needs.
    #[inline(never)]
    pub(super) fn update(&mut self, stream: &mut Stream, unsure: bool) {
        let (lens, average, literals) = stream.lengths();
        // Random bytes that come again somewhere else cost little on average, but their literals are never cheap.
        let mut cost = literals + average.max(48);
        if self.effort == 0 || lens.litlen[EOB + 1] == 1 {
            cost += MORE;
        }
        self.effort = if cost > CHEAP { 0 } else { 1 + unsure as u8 };
        self.set(lens, (average + 8) / 16);
    }

    #[inline(never)]
    pub(super) fn set(&mut self, lens: &Lengths, average: u32) {
        // Symbols that weren't used get typical prices, and lengths that were rare, too. If they were expensive, they would never be
        // used again.
        let bits = |len: u8, typical| if len == 0 { typical } else { len as i32 };
        // From 11 bytes on, two lengths share a symbol and need one more bit.
        let price = |len: usize| {
            let slot = (len - MIN_MATCH).min((len + 5) / 2);
            bits(lens.litlen[EOB + 1 + slot % 16], 7).min(7) + (len > 10) as i32
        };
        let each = average.min(4) as i32;
        // Nothing is better than the longest one, unless a byte costs next to nothing. Then this is good enough.
        let gain = LONG as i32 * each - price(LONG);
        let best = gain.max(each);
        let mut longer = (best - gain) as u8;
        self.long = longer + LONG as u8 * each as u8;
        for len in (MIN_MATCH..=LONG).rev() {
            no_unrolling();
            let this = (best - (len as i32 * each - price(len))).max(0) as u8;
            self.more[len % 16] = this + NOTHING - longer;
            longer = this;
            if let Some(loss) = self.loss.get_mut(len - MIN_MATCH) {
                *loss = (this as u64 * (!0 / 255) | ((1 << (8 * (len - 2))) - 1)).to_le_bytes();
            }
        }
        for (i, &len) in lens.litlen[..256].iter().enumerate() {
            no_unrolling();
            // The second one for a byte moves the first one to the lower half. Gains must not fall too fast for their type.
            let (price, to) = (bits(len, 7).min(each + 10) as u8, &mut self.literal[i % 128]);
            *to = *to >> 4 | price << 4;
        }
        for (i, (to, &len)) in self.offset.iter_mut().zip(&lens.offset).enumerate() {
            no_unrolling();
            *to = (bits(len, 5) + offset_extra(i) as i32) as u8;
        }
        (self.no_literal, self.best, self.average) = ((best - each) as u8, best as u8, each as u8);
        self.above = average.saturating_sub(4).min(4) as u8;
    }
}

/// What there is to know about a match in a byte: the price of its offset in the lowest 5 bits, and how many bytes it has - 2 in
/// the others. These are the bits for the price.
pub(super) const PRICE: u8 = 31;
const _: () = assert!(15 + 13 <= PRICE);

simd! {
    /// Finds out what a literal loses at each position of a chunk, and what there is to know about the match.
    pub(super) fn price(cpu, work: &mut Middle) {
        let Middle { longs: Longs { bytes: losses, .. }, matches: known, found, prices, chunk, .. } = work;
        let no_literal = cpu.all(prices.no_literal);
        let parts: &[[u8; 16]; 8] = prices.literal.as_chunks().0.first_chunk().unwrap();
        let mut literals = [no_literal; 8];
        for (to, part) in literals.iter_mut().zip(parts) {
            *to = cpu.table(part);
        }
        let two = cpu.all(2);
        let mut matches = |at| {
            let len = cpu.times_32(cpu.minus(cpu.load(&found.len, at), two));
            let price = cpu.look_up_32(&prices.offset, cpu.symbols(cpu.load_16(&found.offset, at)));
            cpu.store(known, at, cpu.or(price, len));
        };
        // A CPU with 16 registers has none left for the numbers that the matches need.
        let together = S::N < LANES;
        for at in every(S::N, chunk.end()) {
            let bytes = cpu.row(bytes_at(&found.window, (chunk.position + FRONT + at) as u16), 0);
            cpu.store(losses, at, cpu.add(cpu.look_up(literals, bytes), no_literal));
            if together {
                matches(at);
            }
        }
        if !together {
            every(S::N, chunk.end()).for_each(matches);
        }
        // What is behind the end is neither good nor bad.
        for at in chunk.size..chunk.end() {
            no_unrolling();
            losses[at % CHUNK] = prices.best;
        }
    }
}
