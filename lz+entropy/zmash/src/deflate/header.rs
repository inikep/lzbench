//! The header of dynamic blocks: the lengths of all codewords, themselves compressed
use super::bits::BitWriter;
use super::codes::{Code, Runs};
use super::table::{Reversed, Table, write_entries};
use super::tables::*;
use super::tokens::{ENTRY, HEAD};
use super::write::write;
use crate::common::*;
#[cfg(test)]
use crate::mem::{Junk, spoil};

/// More than there can be tokens, and a power of two, so that indices can't be too large
const ROOM: usize = 512;

zeroable! {
    /// A header that is ready to be written
    #[repr(C)] // What comes first needs less code.
    pub(crate) struct Header {
        /// How many lengths are sent for literals and lengths, for offsets, and for the precode
        sent: [usize; 3],
        /// The lengths of the precode's codewords as they are sent
        pub(super) precode_lens: u64,
        count: usize,
        /// How often each symbol of the precode comes: the lengths themselves, and 16 to 18, which repeat a length
        counts: [u32; 40],
        /// The symbol where tokens have the number of an entry, and its extra bits where they have those of an offset
        tokens: [[u8; 4]; ROOM + 1],
        code: Code,
    }
}

impl Header {
    /// Puts junk into all that earlier blocks may have changed. Nobody writes the second and third token, and there are 19 symbols.
    #[cfg(test)]
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        spoil(self, junk);
        self.tokens[1..HEAD].fill([0; 4]);
        self.counts[20..].fill(0);
    }

    /// Prepares the header for two codes, and returns its size in bits, without the 3 bits that every block starts with.
    pub(crate) fn make(&mut self, runs: &mut Runs, codes: &[Code; 2]) -> u64 {
        // The others are always 0.
        *self.counts.first_chunk_mut::<20>().unwrap() = [0; 20];
        let mut at = HEAD;
        for (sent, code) in self.sent.iter_mut().zip(codes) {
            let mut start = code.first;
            for &[end, len] in code.parts() {
                at = put(&mut self.tokens, &mut self.counts, at, len, end - start);
                start = end;
            }
            *sent = (start - code.first) as usize;
        }
        self.count = at;

        let mut bits = self.code.make(runs, &self.counts, [PRECODE as u32, MAX_PRE_CODELEN as u32], false);
        let (mut lens, mut start) = (0u64, PRECODE as u32);
        for &[end, len] in self.code.parts() {
            for symbol in start..end {
                no_unrolling();
                lens |= (len as u64) << (3 * PRECODE_PLACE[symbol as usize % 32]);
            }
            start = end;
        }
        // At least four are sent.
        self.sent[2] = ((lens | 1 << 9).ilog2() / 3 + 1) as usize;
        self.precode_lens = lens;
        let counts = &self.counts;
        bits += (2 * counts[16] + 3 * counts[17] + 7 * counts[18]) as u64;
        bits + 5 + 5 + 4 + 3 * self.sent[2] as u64
    }

    /// Starts a block, which can be the last one, with this header. The first entries for matches in the table are used for it.
    pub(crate) fn write(&mut self, last: bool, table: &mut Table, reversed: &Reversed, out: &mut BitWriter) {
        let [litlens, offsets, precodes] = self.sent;
        let kind = last as usize | (BLOCK_DYNAMIC as usize) << 1;
        out.put((kind | (litlens - 257) << 3 | (offsets - 1) << 8 | (precodes - 4) << 13) as u64, 17);
        out.put(self.precode_lens, 3 * precodes as u64);
        write_entries(table, reversed, &self.code, PRECODE + 16);
        self.tokens[0] = ((self.count - HEAD) as u32).to_le_bytes();
        write(table, &self.tokens[..self.count % ROOM], &[], out);
    }
}

/// What stands for several lengths: 16 repeats the one before it, 17 and 18 are for unused symbols. For each, this is the token for
/// none, what each one more adds to that, and how many it can be for. There have to be at least 3 or 11.
static REPEATS: [[u32; 3]; 3] = [repeat(16, 2, [3, 6]), repeat(17, 3, [3, 10]), repeat(18, 7, [11, 138])];
const fn repeat(symbol: u32, extra: u32, [least, most]: [u32; 2]) -> [u32; 3] {
    let one = 1 << (ENTRY - extra);
    [((PRECODE as u32 + symbol) << ENTRY) - least * one, one, most]
}

/// Adds tokens for `n` codewords of the same length, or for unused symbols if that is 0. Returns where the next one goes.
#[inline(always)]
fn put(tokens: &mut [[u8; 4]; ROOM + 1], counts: &mut [u32; 40], mut at: usize, len: u32, n: u32) -> usize {
    // The first codeword of a length can't be a repeated one.
    let alone = (PRECODE as u32 + len) << ENTRY;
    tokens[at % ROOM] = alone.to_le_bytes();
    let used = (len != 0) as u32;
    at += used as usize;
    counts[len as usize % 32] += used;
    let mut left = n - used;
    loop {
        no_unrolling();
        let [none, one, most] = REPEATS[if used != 0 { 0 } else { 1 + (left > 10) as usize }];
        // Two that are left over cost more than another symbol, which takes three.
        let some = if unlikely(left > most) { most - (left == most + 2) as u32 } else { left };
        // If there are less than 3, each gets a token.
        let (token, n) = if some < 3 { (alone, some) } else { (none + some * one, 1) };
        let to: &mut [_; 2] = tokens[at % ROOM..].first_chunk_mut().unwrap();
        *to = [token, alone].map(u32::to_le_bytes);
        at += n as usize;
        counts[(token >> ENTRY) as usize % 32] += n;
        left -= some;
        if left == 0 {
            return at;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tokens::OFFSETS;
    use super::*;

    /// Codewords of the same length are sent with as few symbols as possible.
    #[test]
    fn few_symbols() {
        // `most` is how many one symbol can stand for.
        let least = |n: usize, most| if n < 3 { n } else { n.div_ceil(most) };
        let (mut header, mut runs) = (crate::mem::zeroed::<Header>().unwrap(), crate::mem::zeroed::<Runs>().unwrap());
        let mut codes = crate::mem::zeroed::<[Code; 2]>().unwrap();
        for n in (1..256).step_by(if cfg!(miri) { 50 } else { 1 }) {
            let more = n % 28;
            codes[0].set(0, &[[n as u32, 8], [256, 0], [257, 8]]);
            codes[1].set(OFFSETS as u32, &[[291 + more as u32, 8]]);
            header.make(&mut runs, &codes);
            let want = 1 + least(n - 1, 6) + least(256 - n, 138) + 1 + 1 + least(2 + more, 6);
            assert_eq!(header.count - HEAD, want, "{n} codewords, and {more} more offsets");
        }
    }
}
