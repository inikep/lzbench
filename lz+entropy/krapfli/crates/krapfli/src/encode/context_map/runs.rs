// SPDX-License-Identifier: MIT
//! Zero runs of a context map chosen by cost: a run of `r` zeros is split
//! into tokens (symbol 0 for one zero, symbol `k` in `1..=RLEMAX` for
//! `2^k..2^(k+1)` zeros with `k` extra bits) minimizing the total bits under
//! given symbol costs. This is an unbounded knapsack over the run length,
//! solved with one sliding-window minimum per run symbol.

use crate::checked;
use std::collections::VecDeque;

/// Best split of one run length: total cost, last token symbol, and the
/// run length left before that token.
#[derive(Debug, Clone, Copy)]
struct Entry {
    cost: u64,
    symbol: u32,
    from: usize,
}

/// Tokens of `values` with optimal zero runs; `costs[s]` is the code
/// length of symbol `s` (symbols `rle_max + v` code value `v`). `None` if an
/// allocation fails.
pub(super) fn optimal_tokens(
    values: &[u8],
    rle_max: u32,
    costs: &[u32],
) -> Option<Vec<(u16, u32)>> {
    let table = run_table(longest_run(values), rle_max, costs)?;
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(&v) = values.get(i) {
        if v != 0 {
            let sym = u32::from(v).saturating_add(rle_max);
            out.push((u16::try_from(sym).unwrap_or(0), 0));
            i = i.saturating_add(1);
            continue;
        }
        let run = values
            .get(i..)
            .map_or(1, |r| r.iter().take_while(|&&x| x == 0).count())
            .max(1);
        emit(&table, run, &mut out);
        i = i.saturating_add(run);
    }
    Some(out)
}

fn longest_run(values: &[u8]) -> usize {
    let (mut best, mut cur) = (0usize, 0usize);
    for &v in values {
        cur = if v == 0 { cur.saturating_add(1) } else { 0 };
        best = best.max(cur);
    }
    best
}

fn cost_at(table: &[Entry], i: usize) -> u64 {
    table.get(i).map_or(u64::MAX, |e| e.cost)
}

/// The cheapest split of every run length up to `longest`; `None` if an
/// allocation fails.
fn run_table(longest: usize, rle_max: u32, costs: &[u32]) -> Option<Vec<Entry>> {
    let mut table: Vec<Entry> = checked::with_capacity(longest.saturating_add(1));
    table.push(Entry {
        cost: 0,
        symbol: 0,
        from: 0,
    });
    let symbols = usize::try_from(rle_max).unwrap_or(0);
    let mut windows: Vec<VecDeque<usize>> =
        checked::filled(symbols.saturating_add(1), VecDeque::new())?;
    let cost_of = |s: usize| u64::from(costs.get(s).copied().unwrap_or(u32::MAX >> 8));
    for r in 1..=longest {
        let mut best = Entry {
            cost: cost_of(0).saturating_add(cost_at(&table, r.saturating_sub(1))),
            symbol: 0,
            from: r.saturating_sub(1),
        };
        for (k, window) in windows.iter_mut().enumerate().skip(1) {
            let lo = 1usize.wrapping_shl(u32::try_from(k).unwrap_or(31));
            let hi = lo.saturating_mul(2).saturating_sub(1);
            // Lengths left before the last token: r - hi ..= r - lo.
            slide(window, &table, r.checked_sub(lo), r.saturating_sub(hi));
            let Some(&from) = window.front() else {
                continue;
            };
            let extra = u64::try_from(k).unwrap_or(u64::MAX);
            let cost = cost_at(&table, from)
                .saturating_add(cost_of(k))
                .saturating_add(extra);
            if cost < best.cost {
                best = Entry {
                    cost,
                    symbol: u32::try_from(k).unwrap_or(0),
                    from,
                };
            }
        }
        table.push(best);
    }
    Some(table)
}

/// Updates a sliding-window minimum: adds index `enter` (if any) and drops
/// indexes below `oldest`. The front is the index of the smallest cost.
fn slide(window: &mut VecDeque<usize>, table: &[Entry], enter: Option<usize>, oldest: usize) {
    if let Some(enter) = enter {
        let value = cost_at(table, enter);
        while window.back().is_some_and(|&b| cost_at(table, b) >= value) {
            window.pop_back();
        }
        window.push_back(enter);
    }
    while window.front().is_some_and(|&f| f < oldest) {
        window.pop_front();
    }
}

/// Appends the tokens of a run of `run` zeros, following `table`.
fn emit(table: &[Entry], run: usize, out: &mut Vec<(u16, u32)>) {
    let start = out.len();
    let mut left = run;
    while left > 0 {
        let Some(e) = table.get(left) else {
            break;
        };
        let covered = left.saturating_sub(e.from).max(1);
        let lo = 1usize.wrapping_shl(e.symbol);
        let extra = if e.symbol == 0 {
            0
        } else {
            covered.saturating_sub(lo)
        };
        out.push((
            u16::try_from(e.symbol).unwrap_or(0),
            u32::try_from(extra).unwrap_or(0),
        ));
        left = left.saturating_sub(covered);
    }
    if let Some(tail) = out.get_mut(start..) {
        tail.reverse();
    }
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
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    fn expand(tokens: &[(u16, u32)], rle_max: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for &(s, e) in tokens {
            let s = u32::from(s);
            if s == 0 {
                out.push(0);
            } else if s <= rle_max {
                out.extend(std::iter::repeat_n(0, ((1u32 << s) + e) as usize));
            } else {
                out.push((s - rle_max) as u8);
            }
        }
        out
    }

    #[test]
    fn tokens_expand_and_are_optimal_for_flat_costs() {
        let mut values = vec![0u8; 300];
        values[5] = 3;
        values[100] = 1;
        values.extend([2, 0, 0, 0, 1, 0]);
        for rle_max in 0..=9u32 {
            let costs = vec![3u32; 3 + rle_max as usize + 1];
            let t = optimal_tokens(&values, rle_max, &costs).unwrap();
            assert_eq!(expand(&t, rle_max), values);
        }
        // With a very cheap symbol 1 (2..=3 zeros), a run of 6 uses it twice.
        let t = optimal_tokens(&[0; 6], 2, &[9, 1, 9, 9]).unwrap();
        assert_eq!(t, vec![(1, 1), (1, 1)]);
    }

    #[test]
    fn missing_symbol_costs_are_prohibitive() {
        // No costs at all: a single zero costs the (large) default for symbol 0.
        let table = run_table(1, 1, &[]).unwrap();
        assert_eq!(table[1].cost, u64::from(u32::MAX >> 8));
        assert_eq!((table[1].symbol, table[1].from), (0, 0));
    }

    #[test]
    fn equal_cost_prefers_the_literal_zero() {
        // Two zeros as two symbol-0 tokens cost 2; one symbol-1 token costs 1 + 1 extra bit.
        let table = run_table(3, 1, &[1, 1]).unwrap();
        assert_eq!(table[2].cost, 2);
        assert_eq!((table[2].symbol, table[2].from), (0, 1));
        // One bit cheaper and the run token wins.
        let table = run_table(3, 1, &[1, 0]).unwrap();
        assert_eq!(table[2].cost, 1);
        assert_eq!((table[2].symbol, table[2].from), (1, 0));
        assert_eq!(table[3].cost, 1);
    }
}
