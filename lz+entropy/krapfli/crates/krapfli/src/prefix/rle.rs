// SPDX-License-Identifier: MIT
//! Exact run-length coding of code lengths (RFC 7932 section 3.5) and an
//! exact choice of the code length code.
//!
//! A code length sequence splits into maximal runs of equal values. With the
//! code length code fixed, the cheapest tokenization of each run is
//! independent of every other run: repeat chains (consecutive codes 16, or
//! consecutive codes 17) never cross a run boundary, a literal token resets
//! any chain, and 16 and 17 reset each other. The only coupling is that a
//! run of a non-zero value `v` may start with code 16 only if the previous
//! non-zero length is `v` (initially 8). So the optimal parse is a
//! per-run dynamic program over the run length, computed once per value.

use crate::prefix::read::INITIAL_REPEAT_LEN;
use crate::tables::NUM_CODE_LENGTH_SYMBOLS;

/// A code length symbol (0..=17) with the value of its extra bits.
pub(crate) type Token = (u8, u8);

/// Cost assumed for a code length symbol the current code does not have.
const ABSENT_COST: u32 = 6;

/// Cost of a token that cannot be used at all.
const NEVER: u32 = 1 << 24;

/// Bits per code length symbol (without extra bits).
pub(crate) type TokenCosts = [u32; NUM_CODE_LENGTH_SYMBOLS];

/// Token costs implied by a code length code; symbols without a codeword
/// get [`ABSENT_COST`], and the symbol of a one-symbol code costs nothing.
pub(crate) fn costs_of(
    lengths: &[u8; NUM_CODE_LENGTH_SYMBOLS],
    bits: &[u8; NUM_CODE_LENGTH_SYMBOLS],
) -> TokenCosts {
    let single = bits.iter().all(|&b| b == 0);
    let mut out = [ABSENT_COST; NUM_CODE_LENGTH_SYMBOLS];
    for ((o, &b), &l) in out.iter_mut().zip(bits).zip(lengths) {
        if b != 0 {
            *o = u32::from(b);
        } else if single && l != 0 {
            *o = 0;
        }
    }
    out
}

/// Flat token costs, a neutral starting point for the parse iteration.
pub(crate) const FLAT_COSTS: TokenCosts = [4; NUM_CODE_LENGTH_SYMBOLS];

/// Optimal costs of runs of one value, extended on demand.
#[derive(Debug, Clone)]
struct RunTable {
    /// Cost of one literal token of the value.
    lit: u32,
    /// Cost of one repeat token, including its extra bits.
    chain: u32,
    /// Extra bits per repeat token (2 for code 16, 3 for code 17).
    shift: u32,
    /// `cost[r]`: cheapest tokens for `r` copies when a chain may start.
    cost: Vec<u32>,
    /// `choice[r]`: 0 for a literal first, else the length of a leading chain.
    choice: Vec<u16>,
}

/// Inclusive ranges of run lengths covered by chains of 1, 2, ... tokens.
fn chain_levels(shift: u32, upto: usize) -> Vec<(usize, usize)> {
    let span = 1usize.wrapping_shl(shift).saturating_sub(1);
    let mut out = Vec::new();
    let (mut lo, mut hi) = (3usize, 3usize.saturating_add(span));
    while lo <= upto {
        out.push((lo, hi));
        lo = lo.saturating_sub(2).wrapping_shl(shift).saturating_add(3);
        hi = hi
            .saturating_sub(2)
            .wrapping_shl(shift)
            .saturating_add(3)
            .saturating_add(span);
    }
    out
}

impl RunTable {
    fn new(lit: u32, chain_symbol: u32, shift: u32) -> Self {
        Self {
            lit,
            chain: chain_symbol.saturating_add(shift),
            shift,
            cost: Vec::from([0]),
            choice: Vec::from([0]),
        }
    }

    /// Extends the table to runs of length `upto`.
    fn extend(&mut self, upto: usize) {
        let levels = chain_levels(self.shift, upto);
        for r in self.cost.len()..=upto {
            let prev = self.cost.get(r.saturating_sub(1)).copied().unwrap_or(NEVER);
            let literal_first = (self.lit.saturating_add(prev), 0usize);
            let (best, pick) = levels
                .iter()
                .zip(1u32..)
                .filter_map(|(&(lo, hi), tokens)| {
                    let base = self.chain.saturating_mul(tokens);
                    self.best_chain(r, (lo, hi.min(r)), base)
                })
                .fold(literal_first, |a, b| if b.0 < a.0 { b } else { a });
            self.cost.push(best);
            self.choice.push(u16::try_from(pick).unwrap_or(0));
        }
    }

    /// Cheapest leading chain of `m` in `lo..=hi` (cost `base`) for a run of `r`.
    fn best_chain(&self, r: usize, (lo, hi): (usize, usize), base: u32) -> Option<(u32, usize)> {
        (lo..=hi)
            .map(|m| {
                let rest = match r.checked_sub(m).and_then(|x| x.checked_sub(1)) {
                    None => 0,
                    Some(left) => self
                        .lit
                        .saturating_add(self.cost.get(left).copied().unwrap_or(NEVER)),
                };
                (base.saturating_add(rest), m)
            })
            .min()
    }

    fn run_cost(&mut self, r: usize) -> u32 {
        if r >= self.cost.len() {
            self.extend(r);
        }
        self.cost.get(r).copied().unwrap_or(NEVER)
    }
}

/// Optimal per-run tokenization under fixed token costs.
#[derive(Debug, Clone)]
pub(crate) struct RunCoster {
    tables: Vec<RunTable>,
}

impl RunCoster {
    /// A coster for the given token costs.
    pub(crate) fn new(costs: &TokenCosts) -> Self {
        let tables = (0..16usize)
            .map(|v| {
                let lit = costs.get(v).copied().unwrap_or(NEVER);
                if v == 0 {
                    RunTable::new(lit, costs[17], 3)
                } else {
                    RunTable::new(lit, costs[16], 2)
                }
            })
            .collect();
        Self { tables }
    }

    /// Cost of a run of `r` copies of `value`; `prev` is the previous non-zero length.
    pub(crate) fn run(&mut self, value: u8, r: usize, prev: u8) -> u32 {
        let Some(t) = self.tables.get_mut(usize::from(value)) else {
            return NEVER;
        };
        if value == 0 || prev == value {
            t.run_cost(r)
        } else {
            let rest = t.run_cost(r.saturating_sub(1));
            t.lit.saturating_add(rest)
        }
    }

    /// Cost of the whole sequence `lengths` (trailing zeros are free).
    #[cfg(test)]
    pub(crate) fn sequence(&mut self, lengths: &[u8]) -> u32 {
        self.sequence_from(lengths, INITIAL_REPEAT_LEN)
    }

    /// Cost of `lengths` when the previous non-zero length is `prev`
    /// (trailing zeros are free).
    #[cfg(test)]
    pub(crate) fn sequence_from(&mut self, lengths: &[u8], prev: u8) -> u32 {
        let mut total = 0u32;
        runs_from(lengths, prev, |value, r, prev| {
            total = total.saturating_add(self.run(value, r, prev));
        });
        total
    }

    /// The optimal tokens of `lengths`.
    pub(crate) fn tokens(&mut self, lengths: &[u8]) -> Vec<Token> {
        let mut out = Vec::new();
        for_each_run(lengths, |value, r, prev| {
            let mut left = r;
            if value != 0 && prev != value {
                out.push((value, 0));
                left = left.saturating_sub(1);
            }
            if let Some(t) = self.tables.get_mut(usize::from(value)) {
                t.run_cost(left);
                emit_run(t, value, left, &mut out);
            }
        });
        out
    }
}

/// Appends the optimal tokens of `r` copies of `value` (a chain may start).
fn emit_run(t: &RunTable, value: u8, mut r: usize, out: &mut Vec<Token>) {
    let symbol = if value == 0 { 17 } else { 16 };
    while r > 0 {
        let pick = usize::from(t.choice.get(r).copied().unwrap_or(0));
        if pick == 0 {
            out.push((value, 0));
            r = r.saturating_sub(1);
            continue;
        }
        push_chain(out, symbol, t.shift, pick);
        r = r.saturating_sub(pick);
        if r > 0 {
            out.push((value, 0));
            r = r.saturating_sub(1);
        }
    }
}

/// Emits the repeat chain of code `symbol` covering exactly `reps >= 3` lengths.
pub(crate) fn push_chain(out: &mut Vec<Token>, symbol: u8, extra_bits: u32, reps: usize) {
    let mask = 1usize.wrapping_shl(extra_bits).wrapping_sub(1);
    let start = out.len();
    let mut rest = reps.saturating_sub(3);
    loop {
        out.push((symbol, u8::try_from(rest & mask).unwrap_or(0)));
        rest = rest.wrapping_shr(extra_bits);
        if rest == 0 {
            break;
        }
        rest = rest.saturating_sub(1);
    }
    if let Some(tail) = out.get_mut(start..) {
        tail.reverse();
    }
}

/// Calls `f(value, run_length, previous_nonzero)` for every maximal run of
/// `lengths` up to its last non-zero entry.
pub(crate) fn for_each_run(lengths: &[u8], f: impl FnMut(u8, usize, u8)) {
    runs_from(lengths, INITIAL_REPEAT_LEN, f);
}

/// As [`for_each_run`], with the previous non-zero length starting at `prev`.
fn runs_from(lengths: &[u8], mut prev: u8, mut f: impl FnMut(u8, usize, u8)) {
    let end = lengths
        .iter()
        .rposition(|&l| l != 0)
        .map_or(0, |p| p.saturating_add(1));
    let body = lengths.get(..end).unwrap_or(&[]);
    let mut i = 0usize;
    while let Some(&value) = body.get(i) {
        let r = body
            .get(i..)
            .map_or(1, |rest| rest.iter().take_while(|&&x| x == value).count())
            .max(1);
        f(value, r, prev);
        if value != 0 {
            prev = value;
        }
        i = i.saturating_add(r);
    }
}

/// Token histogram.
pub(crate) fn token_histogram(tokens: &[Token]) -> [u32; NUM_CODE_LENGTH_SYMBOLS] {
    let mut h = [0u32; NUM_CODE_LENGTH_SYMBOLS];
    for &(s, _) in tokens {
        if let Some(x) = h.get_mut(usize::from(s)) {
            *x = x.saturating_add(1);
        }
    }
    h
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::excessive_nesting
)]
mod tests {
    use super::*;

    /// Lengths decoded from tokens with the RFC repeat semantics.
    pub(crate) fn expand(tokens: &[Token]) -> Vec<u8> {
        let mut out = Vec::new();
        let (mut prev, mut repeat, mut repeat_len) = (8u8, 0usize, 0u8);
        for &(s, e) in tokens {
            if s < 16 {
                out.push(s);
                repeat = 0;
                if s != 0 {
                    prev = s;
                }
                continue;
            }
            let (shift, value) = if s == 16 { (2, prev) } else { (3, 0) };
            if repeat_len != value {
                repeat = 0;
                repeat_len = value;
            }
            let old = repeat;
            if repeat > 0 {
                repeat = (repeat - 2) << shift;
            }
            repeat += usize::from(e) + 3;
            out.extend(std::iter::repeat_n(value, repeat - old));
        }
        out
    }

    #[test]
    fn chain_ranges() {
        assert_eq!(
            chain_levels(2, 100),
            vec![(3, 6), (7, 22), (23, 86), (87, 342)]
        );
        assert_eq!(chain_levels(3, 80), vec![(3, 10), (11, 74), (75, 586)]);
        for r in 3..700 {
            let mut t = Vec::new();
            push_chain(&mut t, 17, 3, r);
            assert_eq!(expand(&t), vec![0; r]);
        }
    }

    #[test]
    fn parse_round_trips() {
        let costs: TokenCosts = [3, 4, 4, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 4, 3];
        let mut seed = 99u64;
        for _ in 0..300 {
            let mut lengths = Vec::new();
            while lengths.len() < 300 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let v = ((seed >> 40) % 16) as u8;
                let r = ((seed >> 20) % 40) as usize + 1;
                lengths.extend(std::iter::repeat_n(v, r));
            }
            let mut rc = RunCoster::new(&costs);
            let tokens = rc.tokens(&lengths);
            let end = lengths.iter().rposition(|&l| l != 0).map_or(0, |p| p + 1);
            assert_eq!(expand(&tokens), lengths[..end].to_vec());
            let priced: u32 = tokens
                .iter()
                .map(|&(s, _)| {
                    costs[s as usize]
                        + if s == 16 {
                            2
                        } else if s == 17 {
                            3
                        } else {
                            0
                        }
                })
                .sum();
            assert_eq!(priced, rc.sequence(&lengths));
        }
    }

    #[test]
    fn costs_of_a_one_symbol_code_are_free_for_that_symbol_only() {
        let mut lengths = [0u8; NUM_CODE_LENGTH_SYMBOLS];
        let bits = [0u8; NUM_CODE_LENGTH_SYMBOLS];
        lengths[5] = 1;
        let costs = costs_of(&lengths, &bits);
        for (s, &c) in costs.iter().enumerate() {
            assert_eq!(c, if s == 5 { 0 } else { ABSENT_COST }, "symbol {s}");
        }
        // With real codewords the costs are the codeword lengths.
        let mut bits = [0u8; NUM_CODE_LENGTH_SYMBOLS];
        bits[1] = 1;
        bits[2] = 2;
        bits[3] = 2;
        let costs = costs_of(&lengths, &bits);
        assert_eq!(
            (costs[1], costs[2], costs[3], costs[5]),
            (1, 2, 2, ABSENT_COST)
        );
    }

    #[test]
    fn random_costs_parse_round_trips_and_prices_match() {
        let mut seed = 7u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as u32
        };
        for _ in 0..400 {
            let mut costs: TokenCosts = [0; NUM_CODE_LENGTH_SYMBOLS];
            for c in &mut costs {
                *c = next() % 9 + 1;
            }
            let mut lengths = Vec::new();
            for _ in 0..6 {
                let v = [0u8, 0, 5, 7][(next() % 4) as usize];
                let r = (next() % 70) as usize + 1;
                lengths.extend(std::iter::repeat_n(v, r));
            }
            lengths.push(3);
            let mut rc = RunCoster::new(&costs);
            let tokens = rc.tokens(&lengths);
            assert_eq!(expand(&tokens), lengths);
            let priced: u32 = tokens
                .iter()
                .map(|&(s, _)| {
                    costs[s as usize] + [0, 2, 3][usize::from(s == 16) + 2 * usize::from(s == 17)]
                })
                .sum();
            assert_eq!(priced, rc.sequence(&lengths));
        }
    }

    /// Cheapest token sequence that expands exactly to `target`, found by exhaustive search
    /// over the RFC repeat semantics (an independent reference for the run DP).
    fn brute_cost(costs: &TokenCosts, target: &[u8]) -> u32 {
        type Key = (usize, u8, usize, u8);
        fn go(
            costs: &TokenCosts,
            target: &[u8],
            memo: &mut std::collections::HashMap<Key, u32>,
            key: Key,
        ) -> u32 {
            let (pos, prev, repeat, repeat_len) = key;
            if pos == target.len() {
                return 0;
            }
            if let Some(&c) = memo.get(&key) {
                return c;
            }
            let mut best = u32::MAX;
            let lit = target[pos];
            let next_prev = if lit == 0 { prev } else { lit };
            let rest = go(costs, target, memo, (pos + 1, next_prev, 0, repeat_len));
            best = best.min(costs[usize::from(lit)].saturating_add(rest));
            for (sym, shift) in [(16usize, 2u32), (17, 3)] {
                let value = if sym == 16 { prev } else { 0 };
                for e in 0..(1usize << shift) {
                    let (base, rlen) = if repeat_len == value {
                        (repeat, repeat_len)
                    } else {
                        (0, value)
                    };
                    let grown = if base > 0 { (base - 2) << shift } else { 0 };
                    let new_repeat = grown + e + 3;
                    let delta = new_repeat - base;
                    let end = pos + delta;
                    if end > target.len() || target[pos..end].iter().any(|&t| t != value) {
                        continue;
                    }
                    let rest = go(costs, target, memo, (end, prev, new_repeat, rlen));
                    let c = costs[sym] + shift + rest;
                    best = best.min(c);
                }
            }
            memo.insert(key, best);
            best
        }
        let end = target.iter().rposition(|&l| l != 0).map_or(0, |p| p + 1);
        let mut memo = std::collections::HashMap::new();
        go(costs, &target[..end], &mut memo, (0, 8, 0, 0))
    }

    #[test]
    fn run_costs_are_optimal() {
        let mut seed = 0x1234_5678u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as u32
        };
        for _ in 0..150 {
            let mut costs: TokenCosts = [0; NUM_CODE_LENGTH_SYMBOLS];
            for c in &mut costs {
                *c = next() % 7 + 1;
            }
            let mut lengths = Vec::new();
            for _ in 0..4 {
                let v = [0u8, 0, 5, 8][(next() % 4) as usize];
                let r = (next() % 14) as usize + 1;
                lengths.extend(std::iter::repeat_n(v, r));
            }
            lengths.push(2);
            let mut rc = RunCoster::new(&costs);
            assert_eq!(
                rc.sequence(&lengths),
                brute_cost(&costs, &lengths),
                "{lengths:?}"
            );
        }
    }

    #[test]
    fn ties_keep_literals_and_the_shortest_chain() {
        // Three zeros: literals cost 3 * 2 = 6, one code 17 costs 3 + 3 = 6. Literals win a tie.
        let mut costs: TokenCosts = [9; NUM_CODE_LENGTH_SYMBOLS];
        costs[0] = 2;
        costs[17] = 3;
        let mut rc = RunCoster::new(&costs);
        assert_eq!(
            rc.tokens(&[0, 0, 0, 4]),
            vec![(0, 0), (0, 0), (0, 0), (4, 0)]
        );
        // One cheaper: the chain wins.
        costs[17] = 2;
        let mut rc = RunCoster::new(&costs);
        assert_eq!(rc.tokens(&[0, 0, 0, 4]), vec![(17, 0), (4, 0)]);
        // Literals cost 6 and a code 16 chain costs 4 + 2; the previous length starts at 8.
        let mut costs: TokenCosts = [9; NUM_CODE_LENGTH_SYMBOLS];
        costs[8] = 2;
        costs[16] = 4;
        let mut rc = RunCoster::new(&costs);
        assert_eq!(rc.tokens(&[8, 8, 8]), vec![(8, 0), (8, 0), (8, 0)]);
    }

    #[test]
    fn token_histogram_counts_symbols() {
        let tokens = [(3, 0), (3, 0), (16, 1), (17, 2), (0, 0)];
        let h = token_histogram(&tokens);
        let mut want = [0u32; NUM_CODE_LENGTH_SYMBOLS];
        want[3] = 2;
        want[16] = 1;
        want[17] = 1;
        want[0] = 1;
        assert_eq!(h, want);
    }

    #[test]
    fn a_literal_separates_two_chains_of_one_run() {
        // Adjacent repeat tokens extend each other, so what is left after a
        // chain must start with a literal even if the table would chain it.
        let mut table = RunTable::new(1, 1, 2);
        table.choice = vec![0; 11];
        table.choice[10] = 6;
        table.choice[4] = 3;
        let mut tokens = Vec::from([(5, 0)]);
        emit_run(&table, 5, 10, &mut tokens);
        assert_eq!(expand(&tokens), [5; 11]);
    }
}
