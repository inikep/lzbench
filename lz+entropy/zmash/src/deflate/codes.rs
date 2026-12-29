//! Huffman codes: how long each codeword is, and then the codewords
use super::simd::{VECTORS, masks};
use crate::common::*;
#[cfg(test)]
use crate::mem::{Junk, spoil};

/// More than the symbols that a code can have, and a power of two, so that indices can't be too large
const ROOM: usize = 512;

/// Neighbors whose codewords have the same length: the symbol after the last one, and the length, or 0 if they are unused.
/// The next part starts where this one ends.
pub(crate) type Part = [u32; 2];

zeroable! {
    /// A Huffman code
    #[repr(C)]
    pub(crate) struct Code {
        /// The first symbol
        pub(crate) first: u32,
        /// How many parts there are. The first one has the number 1.
        pub(crate) count: usize,
        parts: [Part; ROOM],
    }
}

zeroable! {
    /// What is only needed while a code is made
    #[repr(C)]
    pub(crate) struct Runs {
        /// They have numbers from 1 on.
        runs: [Run; ROOM],
        /// For each symbol, the sum of all counts in front of it. Where 32 symbols are unused, this is only there for the first one and
        /// the one in the middle.
        pub(crate) sums: [u32; ROOM],
        /// A bit for each symbol that is used, and for each one that is far away from the next one. The first 32 of `used` and those
        /// behind the last symbol are always 0.
        used: [[u16; 2]; 16],
        far: [[u16; 2]; 16],
    }
}

zeroable! {
    /// Neighbors that are handled together, either used or unused ones
    #[derive(Clone, Copy)]
    struct Run {
        /// The symbol after the last one
        end: u32,
        /// How many symbols it has, and the sum of their counts, which is 0 if they don't get codewords
        symbols: u32,
        count: u32,
        /// 8 times the binary logarithm of the part of the code space that each symbol should get
        class: u32,
        /// How many of the symbols get a codeword that is one bit shorter
        shorter: u32,
        /// The run before it in the same list
        before: u32,
    }
}

/// Shares are put into classes: 8 steps for each power of two.
const STEPS: usize = 8;

/// 8 times the binary logarithm of a mean over 2^`shift`, with straight lines between the powers of two, rounded down. If that is
/// less than 0, it is 0.
#[inline(always)]
fn log(sum: u32, n: u32, shift: u32) -> u32 {
    if VECTORS { log_float(sum, n, shift) } else { log_int(sum, n, shift) }
}
/// The highest bits of a float are just that. This is for CPUs that have them.
#[inline(always)]
fn log_float(sum: u32, n: u32, shift: u32) -> u32 {
    let (mean, one) = (sum as i32 as f32 / n as i32 as f32, 127 + shift);
    let least = f32::from_bits(one << 23);
    // This is a single instruction, unlike `max`, and unlike anything with integers, the compiler never makes a branch out of it.
    #[allow(clippy::manual_clamp)]
    let mean = if mean > least { mean } else { least };
    (mean.to_bits() >> 20) - one * STEPS as u32
}
#[inline(always)]
fn log_int(sum: u32, n: u32, shift: u32) -> u32 {
    let x = (8 * sum / n).max(8 << shift);
    let zeros = x.leading_zeros();
    8 * (28 - shift - zeros) + (x << zeros >> 28) - 8
}

/// Adds the unused symbols between used ones, if there are no more than 3 in a row. The other two are the 32 symbols before and
/// after these. The result also has a bit for the first one of those after these.
#[inline(always)]
fn fill_holes(before: u32, used: u32, after: u32) -> u64 {
    // Everything is made 3 symbols wider and then narrower again.
    let around = (before >> 29) as u64 | (used as u64) << 3 | (after as u64) << 35;
    let wide = around | around << 1;
    let wide = wide | wide << 2;
    let narrow = wide & wide >> 1;
    (narrow & narrow >> 2) >> 3
}

impl Runs {
    /// Puts junk into all that earlier codes may have changed. Nobody writes the sums at the end and the first 32 bits.
    #[cfg(test)]
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        spoil(self, junk);
        self.sums[NUM_LITLEN + 1..].fill(0);
        self.used[0] = [0; 2];
    }
}

impl Code {
    /// Makes a code with codewords of at most `limit` bits, and returns the size of all of them together. There is a count for each
    /// symbol from `first` on, and one more. The number of symbols is a multiple of 32.
    ///
    /// It isn't quite the shortest code, but takes a fraction of the time, because it needs no tree and sorts nothing.
    ///
    /// A codeword of n bits takes 2^-n of the code space, and the best share for a symbol would be its share of the
    /// counts. So each gets the largest power of two that isn't larger than its count. What is left of the space then
    /// goes to the symbols that profit most from one bit less, for the space that this takes: those with the largest
    /// count per space, which is a number between 1 and 2.
    ///
    /// If it's `smooth`, the header gets shorter, which matters more than the last bits of the codewords: neighbors whose
    /// counts differ so little that it may well be chance get codewords of the same length. Up to 3 unused symbols between
    /// used ones get a codeword, too, if one of the two beside them comes at most [`NEAR`](super::simd::NEAR) times.
    #[inline(never)]
    pub(crate) fn make(&mut self, work: &mut Runs, counts: &[u32], [first, limit]: [u32; 2], smooth: bool) -> u64 {
        // Those before the first group and after the last one are empty.
        let (Runs { used, far, sums, runs }, mut total) = (work, 0u32);
        masks(counts, &mut used[1..], far);
        let all = |[low, high]: [u16; 2]| low as u32 | (high as u32) << 16;
        let groups = counts.len() / 32 % 16;
        used[(groups + 1) % 16] = [0; 2];
        for (i, group) in counts.as_chunks::<32>().0.iter().enumerate() {
            let sums: &mut [_; 33] = sums[32 * (i % 15)..].first_chunk_mut().unwrap();
            (sums[0], sums[16]) = (total, total);
            if used[(i + 1) % 16] != [0; 2] || groups == 1 {
                for k in 0..32 {
                    no_unrolling();
                    total += group[k];
                    sums[k + 1] = total;
                }
            }
        }
        self.first = first;
        let mut symbols = 32 * groups as u32;
        if groups == 1 {
            // Some decoders reject a code with fewer than two symbols, so a neighbor gets a codeword, too, or the first two symbols.
            let only = all(used[1]);
            if only & only.wrapping_sub(1) == 0 {
                let start = first + (only | 1).ilog2().saturating_sub(1);
                self.set(first, &[[start, 0], [start + 2, 1]]);
                return total as u64;
            }
            symbols = 32;
            if !smooth {
                symbols = if cfg!(target_arch = "aarch64") {
                    only.count_ones()
                } else {
                    // Without an instruction for it, this takes less code.
                    let (mut left, mut n) = (only, 0);
                    while left != 0 {
                        no_unrolling();
                        (left, n) = (left & (left - 1), n + 1);
                    }
                    n
                };
            }
        }

        // All shares together must not get larger than 1. The least one is what a codeword of `limit` bits takes.
        let (mut shift, mut least) = (0u32, if smooth { symbols } else { 0 });
        while (total.saturating_sub(1) >> shift) + 1 + least > 1 << limit {
            no_unrolling();
            (shift, least) = (shift + 1, symbols);
        }

        // For each step, there is a list of the runs that have it, and the space that they take together. Unused symbols are in lists of
        // their own, which nothing looks at.
        let (mut latest, mut needs) = ([0u32; 2 * STEPS], [0u32; 2 * STEPS]);
        let (mut count, mut start, mut sum) = (0, 0, 0);
        for i in 0..groups {
            let [before, now, after] = [i, i + 1, i + 2].map(|i| all(used[i % 16]));
            let (members, apart) = if smooth {
                (fill_holes(before, now, after), all(far[i]))
            } else {
                (now as u64 | (after as u64) << 32, !0)
            };
            // A run ends where the next symbol is far away, or used if this one isn't, or the other way round.
            let mut ends = (members ^ members >> 1) as u32 | members as u32 & apart;
            while ends != 0 {
                let end = 32 * i as u32 + ends.trailing_zeros() + 1;
                ends &= ends - 1;
                let next = sums[end as usize % ROOM];
                let (symbols, sum_before) = (end - start, core::mem::replace(&mut sum, next));
                let of_run = next - sum_before;
                start = end;
                let class = log(of_run, symbols, shift);
                let list = (class as usize % STEPS + STEPS * (of_run == 0) as usize) % (2 * STEPS);
                needs[list] += symbols << (class / STEPS as u32 % 32);
                count += 1;
                let before = core::mem::replace(&mut latest[list], count as u32);
                runs[count % ROOM] = Run { end, symbols, count: of_run, class, shorter: 0, before };
            }
        }

        // The space gets rounded up to a power of two. What is left is less than what one bit less for all would take.
        let all: u32 = needs[..STEPS].iter().sum();
        let longest = 32 - (all - 1).leading_zeros();
        let (mut left, mut step) = ((1 << longest) - all, STEPS - 1);
        while needs[step % STEPS] <= left {
            no_unrolling();
            left -= needs[step % STEPS];
            step -= 1;
        }
        // The rest goes to one run after the other, as far as it fits.
        let mut list = step;
        while left != 0 {
            let mut next = latest[list % STEPS];
            while next != 0 && left != 0 {
                let run = &mut runs[next as usize % ROOM];
                let share = run.class / STEPS as u32 % 32;
                let some = (run.symbols - run.shorter).min(left >> share);
                left -= some << share;
                run.shorter += some;
                if run.shorter == run.symbols {
                    (run.class, run.shorter) = (run.class + STEPS as u32, 0);
                }
                next = run.before;
            }
            if list == 0 {
                // From now on, one bit less takes twice the space, also for the steps above.
                for run in &mut runs[..=count % ROOM] {
                    no_unrolling();
                    // This also goes over the first one, which isn't used.
                    let more = if run.class % STEPS as u32 > step as u32 { STEPS as u32 } else { 0 };
                    run.class = run.class.wrapping_add(more);
                }
                (step, list) = (STEPS - 1, STEPS);
            }
            list -= 1;
        }
        debug_assert!(longest <= limit);

        // Now everything is known. Neighbors of the same length become one part.
        let (mut part, mut bits, mut start, mut last) = (0, 0u32, 0, !0);
        let (mut rest, mut fewer) = (&runs[1..][..count % ROOM], 0);
        while let Some((run, others)) = rest.split_first() {
            no_unrolling();
            let shorter = (run.class % STEPS as u32 > step as u32) as u32;
            let mut len = (longest - run.class / STEPS as u32 - shorter) & mask(run.count != 0);
            let mut end = run.end;
            // If some of a run get one bit less, it has its turn twice: first with their number, and then with 0 for all others.
            fewer ^= run.shorter;
            if unlikely(fewer != 0) {
                (end, len) = (start + fewer, len - 1);
                // This may be less than 0 for a moment.
                bits = bits.wrapping_sub(sums[end as usize % ROOM] - sums[start as usize % ROOM]);
            } else {
                bits = bits.wrapping_add(run.count * len);
                rest = others;
            }
            part += (len != last) as usize;
            self.parts[part % ROOM] = [first + end, len];
            (start, last) = (end, len);
        }
        self.count = part;
        bits as u64
    }

    /// Takes a code whose lengths are known.
    // 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    pub(crate) fn set(&mut self, first: u32, parts: &[Part]) {
        (self.first, self.count) = (first, parts.len());
        for (to, part) in self.parts[1..].iter_mut().zip(parts) {
            no_unrolling();
            *to = *part;
        }
    }

    /// The lengths of all codewords. The symbols behind them are unused.
    #[inline(always)]
    pub(crate) fn parts(&self) -> &[Part] {
        &self.parts[1..][..self.count % ROOM]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{simd::NEAR, table::CONSTANTS, tables::EXTRA, tokens::LENGTHS};
    use super::*;

    /// The shortest possible code with codewords of at most `limit` bits (package-merge). `lens` gets 0 for unused symbols.
    fn optimal_lengths(counts: &[u32], limit: usize, lens: &mut [u8]) {
        // Sorted by count: count << 16 | symbol
        let (mut symbols, mut n) = ([0u64; NUM_LITLEN], 0);
        lens.fill(0);
        for (i, &c) in counts.iter().enumerate() {
            if c != 0 {
                symbols[n] = (c as u64) << 16 | i as u64;
                n += 1;
            }
        }
        if n < 2 {
            let used = (symbols[0] as u16 as usize).max(1); // 1 if there is none
            lens[used - 1..=used].fill(1);
            return;
        }
        symbols[..n].sort_unstable();

        // The list of each length has the symbols and pairs of things from the list before, sorted by count.
        // All that has to be remembered is which are symbols.
        let mut is_symbol = [[false; 2 * NUM_LITLEN]; MAX_CODELEN];
        let (mut list, mut size) = ([0u64; 2 * NUM_LITLEN], 0);
        for flags in is_symbol[..limit].iter_mut().rev() {
            let mut next = [0u64; 2 * NUM_LITLEN];
            let (mut s, mut p, mut k) = (0, 0, 0);
            while s < n || p + 1 < size {
                let pair = if p + 1 < size { list[p] + list[p + 1] } else { u64::MAX };
                if s < n && symbols[s] >> 16 <= pair {
                    (next[k], flags[k]) = (symbols[s] >> 16, true);
                    s += 1;
                } else {
                    next[k] = pair;
                    p += 2;
                }
                k += 1;
            }
            (list, size) = (next, k);
        }
        // Each time that a symbol is among the chosen things of a list, its codeword gets one bit longer.
        let mut take = 2 * n - 2;
        for flags in &is_symbol[..limit] {
            let chosen = flags[..take].iter().filter(|&&s| s).count();
            for s in &symbols[..chosen] {
                lens[*s as u16 as usize] += 1;
            }
            take = 2 * (take - chosen);
        }
    }

    fn cost(counts: &[u32], lens: &[u8]) -> u64 {
        counts.iter().zip(lens).map(|(&c, &l)| c as u64 * l as u64).sum()
    }
    /// How much of the code space is used, in units of 2^-15
    fn space(lens: &[u8]) -> u32 {
        lens.iter().filter(|&&l| l != 0).map(|&l| 1 << (15 - l)).sum()
    }

    fn runs() -> alloc::boxed::Box<Runs> {
        crate::mem::zeroed().unwrap()
    }

    /// Makes a code and checks what is true for all of them. Returns its lengths and its size.
    fn make(code: &mut Code, counts: &[u32], limit: u32, smooth: bool) -> ([u8; 288], u64) {
        let (mut lens, mut last) = ([0; 288], [0, !0]);
        // What is left there from other codes doesn't matter.
        let mut runs = runs();
        const JUNK: u32 = 0x5555_5555;
        runs.sums.fill(JUNK);
        runs.runs.fill(Run { end: JUNK, symbols: JUNK, count: JUNK, class: JUNK, shorter: JUNK, before: JUNK });
        let mut all = counts.to_vec();
        all.push(12345); // Nor does the count behind the last one.
        let bits = code.make(&mut runs, &all, [0, limit], smooth);
        for &[end, len] in code.parts() {
            assert!((last[0] < end || len == 0) && last[1] != len, "Neighbors of the same length are one part.");
            lens[last[0] as usize..end as usize].fill(len as u8);
            last = [end, len];
        }
        assert!(space(&lens) == 1 << 15 && lens.iter().all(|&l| l as u32 <= limit), "limit {limit}, {lens:?}");
        assert!(last[1] != 0 && counts.iter().zip(&lens).all(|(&c, &l)| c == 0 || l != 0));
        assert_eq!(cost(counts, &lens), bits);
        (lens, bits)
    }

    /// The lengths and the codewords of a good code, and its size
    fn good(counts: &[u32], limit: u32) -> ([u8; 288], [u64; 288], u64) {
        let mut code = crate::mem::zeroed::<Code>().unwrap();
        let (lens, bits) = make(&mut code, counts, limit, false);
        let (mut words, mut table) = ([0; 288], [0; 2048]);
        super::super::table::write_entries(&mut table, &CONSTANTS.for_ever().reversed, &code, LENGTHS);
        for i in (0..288).filter(|&i| lens[i] != 0) {
            let extra = if i < LENGTHS { 0 } else { EXTRA[i - LENGTHS] as u64 };
            assert_eq!(table[i] & 63, lens[i] as u64 + extra);
            words[i] = (table[i] & !63) << extra;
        }
        (lens, words, bits)
    }

    /// Both ways to calculate logarithms have the same results.
    #[test]
    fn logarithms() {
        for n in [1, 2, 3, 5, 7, 12, 31, 32, 57, 100, 256, 288] {
            for x in
                (0..1 << 23).step_by(if cfg!(miri) { 123_456 } else { 7 }).chain(0..if cfg!(miri) { 99 } else { 99999 })
            {
                for shift in [0, 1, 7] {
                    assert_eq!(log_float(x, n, shift), log_int(x, n, shift), "{x} / {n}, {shift}");
                }
            }
        }
        for (sum, n, shift, want) in
            [(1, 1, 0, 0), (6, 2, 0, 12), (256, 1, 0, 64), (5, 6, 0, 0), (6, 1, 1, 12), (3, 1, 2, 0)]
        {
            assert_eq!(log_int(sum, n, shift), want);
        }
    }

    #[test]
    fn small_codes() {
        let mut lens = [9; 4];
        for (counts, want) in [([0; 4], [1, 1, 0, 0]), ([7, 0, 0, 0], [1, 1, 0, 0]), ([0, 0, 1, 0], [0, 1, 1, 0])] {
            optimal_lengths(&counts, 7, &mut lens);
            assert_eq!(lens, want);
            let mut all = [0; 32];
            all[..4].copy_from_slice(&counts);
            assert_eq!(good(&all, 7).0[..4], want);
        }
        optimal_lengths(&[1, 1, 2, 4], 3, &mut lens);
        assert_eq!(lens, [3, 3, 2, 1]);
        optimal_lengths(&[1, 1, 2, 4], 2, &mut lens);
        assert_eq!(lens, [2, 2, 2, 2]);
        let mut all = [0; 288];
        all[..4].copy_from_slice(&[2, 4, 1, 1]);
        let (lens, words, bits) = good(&all, 3);
        assert_eq!((&lens[..4], bits), (&[2, 1, 3, 3][..], 14));
        assert_eq!(words[..4], [0b01 << 62, 0, 0b011 << 61, 0b111 << 61]);
    }

    /// The good code is complete, and on average it's hardly longer than the best one.
    #[test]
    fn good_codes() {
        let (mut seed, mut all, mut best) = (1u64, 0, 0);
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            (seed >> 40) % n
        };
        for round in 0..if cfg!(miri) { 14 } else { 3000 } {
            let mut counts = [0u32; 288];
            let (used, bits) = (next(289) as usize, next(22) + 1);
            let steep = next(4);
            for _ in 0..used {
                let c = &mut counts[next(288) as usize];
                *c = (0..steep).fold(next(1 << bits) + 1, |c, _| next(c + 1) + 1) as u32;
            }
            // Each block has at least two symbols: the end, and something in front of it.
            (counts[round as usize % 256], counts[256]) = (1, 1);
            let limit = 13 + round % 3;
            let (mut lens, words, good) = good(&counts, limit);
            // The codewords are what the standard asks for: sorted by length, then by symbol, they are consecutive.
            let mut next = 0;
            for len in 1..=15 {
                next <<= 1;
                for i in (0..288).filter(|&i| lens[i] == len) {
                    assert_eq!(words[i], (next as u64).reverse_bits());
                    next += 1;
                }
            }
            // Single ones can be up to 5% longer, but all together are not.
            optimal_lengths(&counts, limit as usize, &mut lens);
            let shortest = cost(&counts, &lens);
            assert!(
                (shortest..=shortest + shortest / 10).contains(&good),
                "round {round}: {good}, not {shortest} bits"
            );
            all += good;
            best += shortest;
        }
        assert!(cfg!(miri) || all as f64 / (best as f64) < 1.002, "{all} instead of {best} bits");
    }

    /// Powers of two take all of the code space, so if others that come only once are to get a codeword, too, something has
    /// to get a longer one. If it's the symbol with the largest count, all codewords together are up to a sixth longer than
    /// with the best code.
    #[test]
    fn full_space() {
        let (mut code, mut lens) = (crate::mem::zeroed::<Code>().unwrap(), [0; 288]);
        for case in (0..4 * 6 * 4).step_by(if cfg!(miri) { 19 } else { 1 }) {
            let (limit, rare) = ([10, 12, 14, 15][case % 4], [0, 1, 2, 5, 18, 100][case / 4 % 6]);
            let (shift, step) = [(0, 1), (0, 2), (1, 4), (4, 1)][case / 24];
            let mut counts = [0; 288];
            (0..limit).for_each(|i| counts[step * i] = 1 << (limit - 1 - i + shift));
            counts[180..][..rare].fill(1);
            for smooth in [false, false, true, true] {
                // Once from the largest count to the smallest one, and once the other way
                counts.reverse();
                let (_, bits) = make(&mut code, &counts, limit as u32, smooth);
                if !smooth && rare < 100 {
                    optimal_lengths(&counts, limit, &mut lens);
                    let best = cost(&counts, &lens);
                    assert!(
                        bits == best || rare != 0 && bits < best + best / 5,
                        "limit {limit}, {rare} rare ones, {shift}, {step}"
                    );
                }
            }
        }
    }

    /// Up to 3 unused symbols between used ones get a codeword, also where two groups of 32 meet.
    #[test]
    fn holes() {
        let mut code = crate::mem::zeroed::<Code>().unwrap();
        let patterns = (0..1u32 << 10).step_by(if cfg!(miri) { 341 } else { 1 });
        for pattern in patterns.filter(|p| p.count_ones() > 1) {
            for at in [27, 68, 278] {
                let used = |i: usize| (at..at + 10).contains(&i) && pattern >> (i - at) & 1 != 0;
                let counts: [u32; 288] = core::array::from_fn(|i| used(i) as u32);
                for smooth in [false, true] {
                    let lens = make(&mut code, &counts, 15, smooth).0;
                    for i in 0..288 {
                        let is_hole = (1..4).any(|a| i >= a && (1..=4 - a).any(|b| used(i - a) && used(i + b)));
                        assert_eq!(lens[i] != 0, used(i) || smooth && is_hole, "{pattern:b} at {at}, symbol {i}");
                    }
                }
            }
        }
    }

    /// Runs of any length end where the next symbol's count is far away.
    #[test]
    fn long_runs() {
        let (mut code, mut runs) = (crate::mem::zeroed::<Code>().unwrap(), runs());
        let mut seed = 1u64;
        for _ in 0..if cfg!(miri) { 2 } else { 1000 } {
            let (mut counts, mut level) = ([0; 289], 100);
            for count in &mut counts {
                seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                level = if seed >> 59 == 0 { 8 << (seed >> 50 & 7) } else { level };
                *count = level + (seed >> 40) as u32 % (NEAR as u32 + 2);
            }
            code.make(&mut runs, &counts, [0, 15], true);
            let (mut run, mut sum) = (1, 0);
            for i in 0..288 {
                sum += counts[i];
                if i == 287 || counts[i].abs_diff(counts[i + 1]) > NEAR as u32 {
                    assert_eq!([runs.runs[run].end, runs.runs[run].count], [i as u32 + 1, sum]);
                    (run, sum) = (run + 1, 0);
                }
            }
        }
    }

    /// Fibonacci numbers as counts make the longest codewords.
    #[test]
    fn limits() {
        let (mut counts, mut lens) = ([1u32; 32], [0; 32]);
        for i in 2..32 {
            counts[i] = counts[i - 1] + counts[i - 2];
        }
        let mut before = 0;
        for limit in (6..=15).rev() {
            good(&counts, limit as u32);
            optimal_lengths(&counts, limit, &mut lens);
            assert!(space(&lens) == 1 << 15 && lens.iter().all(|&l| l as usize <= limit));
            assert!(cost(&counts, &lens) >= before);
            before = cost(&counts, &lens);
        }
    }
}
