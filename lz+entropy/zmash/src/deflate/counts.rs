//! How often a block uses each symbol
use super::simd::VECTORS;
use super::table::Table;
use super::tables::*;
use super::tokens::*;
use crate::common::*;

/// Tokens and literals get counted in groups of this size, of which a sample has whole ones. All of them count in the same table: with
/// several, a token doesn't have to wait for the same one before it, but adding them up takes as long.
const TOGETHER: usize = 3;
/// A sample has one group out of so many tokens, or two more: which of the two changes after each 512 of them. Both are prime numbers, so
/// in data with records, all their bytes are in it about equally often.
const STEP: usize = 17;
/// Each symbol in a sample counts as so many. That's a bit too much, so what hardly shrinks seems to get larger.
const WEIGHT: u32 = 6;
/// Prices come from the symbols of about so many bytes.
const MEMORY: usize = 1 << 16;

/// How often each symbol of a piece comes. The numbers behind them are 0, with three exceptions: in what [`learn`] makes, the first one is
/// how many bytes the symbols are from, those from [`SAMPLES`] on aren't 0 if some counts are those of samples, and at the best level, the
/// last one is the number of tries.
pub(crate) type Counts = [u32; SYMBOLS + 8];
pub(crate) const SAMPLES: usize = SYMBOLS + 2;

zeroable! {
    /// Memory for counting
    ///
    /// Between two pieces, all of it is 0.
    pub(crate) struct Counter {
        /// For each entry of the table: how many tokens it has. The literals that aren't tokens count for the same entries.
        entries: [u32; ENTRIES],
    }
}

impl Counter {
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.iter().all(|&n| n == 0)
    }

    /// Counts all symbols of a piece, or those of a `sample`, each as [`WEIGHT`]. Returns a bit for each row of matches in the table that may
    /// be needed.
    pub(crate) fn count(&mut self, words: &[[u8; 4]], input: &[u8], sample: bool, symbols: &mut Counts) -> u32 {
        let (step, weight) = if sample { (STEP, WEIGHT) } else { (TOGETHER, 1) };
        let entries = &mut self.entries;
        // Where the next group of tokens, and of literals, begins. If that's behind the end of a part, it's in the next one.
        let mut next = [0; 2];
        for (tokens, literals) in parts(words, input) {
            let tokens = &tokens[HEAD..];
            if let Some(last) = tokens.len().checked_sub(TOGETHER) {
                while next[0] <= last
                    && let Some(group) = tokens.get(next[0]..next[0].wrapping_add(TOGETHER))
                {
                    group.iter().for_each(|token| entries[index(token)] += weight);
                    next[0] += step + (next[0] >> 8 & 2 * sample as usize);
                }
            }
            while let Some(token) = tokens.get(next[0]) {
                no_unrolling();
                entries[index(token)] += weight;
                next[0] += weight as usize;
            }
            next[0] -= tokens.len();
            if let Some(last) = literals.len().checked_sub(TOGETHER) {
                while next[1] <= last
                    && let Some(group) = literals.get(next[1]..next[1].wrapping_add(TOGETHER))
                {
                    group.iter().for_each(|&byte| entries[byte as usize] += weight);
                    next[1] += step + (next[1] >> 8 & 2 * sample as usize);
                }
            }
            next[1] = next[1].saturating_sub(literals.len());
        }
        // A sample may not have all symbols, but each one that there can be has to get a codeword, and each row may be needed.
        collect(entries, symbols, sample as u32)
    }
}

/// Moves the counts of the table to those of the symbols, and adds `one` to each. Returns a bit for each row of matches that it has, or all if
/// `one` isn't 0.
#[inline(never)]
fn collect(entries: &mut [u32; ENTRIES], symbols: &mut Counts, one: u32) -> u32 {
    let (of_symbols, of_matches) = entries.split_at_mut(MATCHES);
    let (lens, offsets) = of_symbols.split_at_mut(OFFSETS);
    let of_matches: &mut [_; ROWS] = of_matches.as_chunks_mut::<COLUMNS>().0.first_chunk_mut().unwrap();
    let mut rows = 0;
    // This goes over all rows without a branch, because nobody can predict which ones are used.
    for (len, row) in of_matches.iter().enumerate() {
        no_unrolling();
        let sum: u32 = row.iter().sum();
        rows |= ((sum != 0) as u32) << len;
        lens[LENGTHS + LENGTH_SLOT[len] as usize] += sum;
    }
    let mut left = rows;
    while left != 0 {
        let row = &mut of_matches[left.trailing_zeros() as usize % ROWS];
        left &= left - 1;
        for (to, counts) in offsets.as_chunks_mut::<4>().0.iter_mut().zip(row.as_chunks_mut::<4>().0) {
            no_unrolling();
            *to = core::array::from_fn(|i| to[i] + counts[i]);
            *counts = [0; 4];
        }
    }
    rows |= one.wrapping_neg();
    // What is behind the symbols are matches, whose counts are 0 by now.
    for (to, counts) in symbols.as_chunks_mut::<4>().0.iter_mut().zip(entries.as_chunks_mut::<4>().0) {
        no_unrolling();
        *to = counts.map(|n| n + one);
        *counts = [0; 4];
    }
    rows
}

/// The size of all extra bits
pub(crate) fn extra_size(counts: &Counts) -> u64 {
    // The first 8 lengths don't have any.
    bits(&counts[LENGTHS + 8..], &EXTRA[8..])
}

/// The size of a block with a table that is given, without the 3 bits that every block starts with: the lowest bits of an entry say how
/// long a codeword is, together with the extra bits.
#[inline(never)]
pub(crate) fn size_with(counts: &Counts, table: &Table) -> u64 {
    let mut size = 0;
    for (&count, &entry) in counts[..SYMBOLS].iter().zip(table) {
        no_unrolling();
        size += count as u64 * (entry & 63);
    }
    size
}

/// The sum of some counts, whose number is a multiple of 4
#[inline(never)]
pub(crate) fn sum(mut counts: &[u32]) -> u32 {
    let mut sums = [0u32; 4];
    while let Some((four, rest)) = counts.split_first_chunk::<4>() {
        counts = rest;
        no_unrolling();
        for i in 0..4 {
            sums[i] = sums[i].wrapping_add(four[i]);
        }
    }
    sums.iter().fold(0, |all, sum| all.wrapping_add(*sum))
}

/// Adds some more counts. Their number is a multiple of 4.
#[inline(always)]
pub(crate) fn add_all(to: &mut [u32], counts: &[u32]) {
    for (all, counts) in to.as_chunks_mut::<4>().0.iter_mut().zip(counts.as_chunks::<4>().0) {
        no_unrolling();
        // This way, the compiler makes a vector of them, even if it doesn't know that the two never overlap.
        *all = core::array::from_fn(|i| all[i] + counts[i]);
    }
}

/// 256 times the binary logarithm of a number below 2^21, plus a constant. For 0, it's 0.
///
/// The highest bits of a float are its logarithm, with straight lines between the powers of two. Those lines are short here,
/// because the float is the fourth power of the number.
#[inline(always)]
pub(crate) fn log(x: u32) -> u32 {
    if VECTORS { log_float(x) } else { log_int(x) }
}
#[inline(always)]
fn log_float(x: u32) -> u32 {
    let square = x as i32 as f32 * x as i32 as f32;
    (square * square).to_bits() >> 17
}
#[inline(always)]
fn log_int(x: u32) -> u32 {
    if x == 0 {
        return 0;
    }
    let square = |x: u32| (x as u64 * x as u64 >> 32) as u32;
    let (a, x) = (x.leading_zeros(), square(x << x.leading_zeros()));
    let (b, x) = (x.leading_zeros(), square(x << x.leading_zeros()));
    let c = x.leading_zeros();
    64 * (253 - 4 * a - 2 * b - c) + (x << c >> 25)
}

/// About how many bits a block takes that has all symbols of both, times 256: the codewords, as short as they could be at best,
/// and the header, 2 bits for each symbol and the `price`. The extra bits, which don't depend on where a block ends, are missing.
#[inline(never)]
pub(crate) fn estimate(a: &Counts, b: &Counts, price: u32) -> u32 {
    let (mut all, mut less, mut unused) = ([0; 4], [0u32; 4], [0; 4]);
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        no_unrolling();
        for i in 0..4 {
            let count = a[i] + b[i];
            all[i] += count;
            less[i] = less[i].wrapping_add(count.wrapping_mul(log(count)));
            unused[i] += (count == 0) as u32;
        }
    }
    // An unused symbol takes away the 2 bits that all of them get below.
    for i in 0..4 {
        less[i] = less[i].wrapping_add(unused[i] << 9);
    }
    let offsets = sum(&a[OFFSETS..]) + sum(&b[OFFSETS..]);
    let mut size = 256 * (2 * a.len() as u32 + price);
    for all in [offsets, sum(&all) - offsets] {
        size = size.wrapping_add(all.wrapping_mul(log(all)));
    }
    size.wrapping_sub(sum(&less))
}

/// Adds the counts of a piece with so many bytes, and forgets as many of the others that are the oldest.
pub(crate) fn learn(recent: &mut Counts, counts: &Counts, bytes: usize) {
    let part = (bytes.min(MEMORY) / (MEMORY / 1024)) as u32;
    for (recent, counts) in recent.as_chunks_mut::<4>().0.iter_mut().zip(counts.as_chunks::<4>().0) {
        no_unrolling();
        for i in 0..4 {
            recent[i] = recent[i] - (recent[i] * part >> 10) + counts[i];
        }
    }
    recent[SYMBOLS] += bytes as u32;
}

/// How many bits each symbol of a code would take if codewords could have any length, or 0 if it isn't used. Returns the size of all
/// symbols together, and their number. At most some million bytes are known, so 32 bits are enough.
#[inline(never)]
pub(crate) fn lengths(counts: &[u32], lens: &mut [u8]) -> (u32, u32) {
    let (number, mut size) = (sum(counts), 0);
    let all = log(number) + 128;
    for (&count, to) in counts.iter().zip(lens) {
        no_unrolling();
        let len = ((all - log(count)) >> 8).clamp(1, 15) * (count != 0) as u32;
        *to = len as u8;
        size += count * len;
    }
    (size, number)
}

/// The size of all symbols together if each has so many bits
#[inline(never)]
pub(crate) fn bits(counts: &[u32], bits: &[u8]) -> u64 {
    let mut sum = 0;
    for (&count, &bits) in counts.iter().zip(bits) {
        no_unrolling();
        sum += count as u64 * bits as u64;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both ways to calculate logarithms have the same results, and they are right.
    #[test]
    fn logarithms() {
        // Without SSE2, x86 rounds twice, and then a few are different. There, the one with floats isn't used.
        let exact = cfg!(any(not(target_arch = "x86"), target_feature = "sse2"));
        assert_eq!((log_float(0), log_int(0)), (0, 0));
        for x in (1..1 << 21).step_by(if cfg!(miri) { 12345 } else { 1 }) {
            assert!(!exact || log_float(x) == log_int(x), "{x}");
            assert!(((x as f64).log2() * 256.0 + 127.0 * 64.0 - log_int(x) as f64).abs() < 6.6, "{x}");
        }
    }
}
