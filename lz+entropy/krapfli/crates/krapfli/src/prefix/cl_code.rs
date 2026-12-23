// SPDX-License-Identifier: MIT
//! Exact choice of the code length code (RFC 7932 section 3.5): a DP over
//! the fixed storage order with the Kraft sum as state finds the complete
//! code (lengths at most 5) minimizing its header bits plus token bits, for
//! every `HSKIP`; the one-symbol form is compared as well. The DP runs
//! backward from the last order position, so one table serves every `HSKIP`.

use crate::checked;
use crate::prefix::memo;
use crate::tables::{CODE_LENGTH_ORDER, NUM_CODE_LENGTH_SYMBOLS};

/// Bit counts of the fixed code for code length code lengths 0..=5.
pub(crate) const CL_CODE_LENS: [u8; 6] = [2, 4, 3, 2, 2, 4];

/// A code length code chosen for a token histogram.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClCode {
    /// Lengths as written in the header.
    pub(crate) lengths: [u8; NUM_CODE_LENGTH_SYMBOLS],
    /// Bits per token (all zero for a one-symbol code).
    pub(crate) bits: [u8; NUM_CODE_LENGTH_SYMBOLS],
    /// `HSKIP` value (0, 2, or 3).
    pub(crate) hskip: u8,
    /// Last order position written.
    pub(crate) last: u8,
    /// Header bits: the `HSKIP` field plus the written lengths.
    pub(crate) header_bits: u64,
    /// Token bits (without extra bits) under this code.
    pub(crate) data_bits: u64,
}

/// One DP cell: the cheapest completion from a state, and the length the
/// state's position takes in it.
#[derive(Debug, Clone, Copy)]
struct Cell {
    cost: u64,
    len: u8,
}

const UNREACHED: Cell = Cell {
    cost: u64::MAX,
    len: 0,
};

/// States of the DP: Kraft sums `0..32` in units of 1/32 (a full sum ends the code).
const SUMS: usize = 32;

/// `cells[p][s]`: the cheapest header plus token bits of order positions
/// `p..` when the lengths before `p` sum to `s` (in units of 1/32), and the
/// length position `p` takes. The code ends at the position where the sum
/// reaches 1, and every later symbol must be unused. One table serves every
/// `HSKIP`, which only moves the first position.
type Suffix = Vec<[Cell; SUMS]>;

/// The code length code minimizing header plus token bits for `hist`, over
/// every complete code with lengths at most 5, every `HSKIP`, and the
/// one-symbol form. `None` if `hist` is empty.
pub(crate) fn best_cl_code(hist: &[u32; NUM_CODE_LENGTH_SYMBOLS]) -> Option<ClCode> {
    memo::cl_code(hist, best_cl_code_uncached)
}

fn best_cl_code_uncached(hist: &[u32; NUM_CODE_LENGTH_SYMBOLS]) -> Option<ClCode> {
    let used: Vec<usize> = (0..NUM_CODE_LENGTH_SYMBOLS)
        .filter(|&s| hist.get(s).is_some_and(|&h| h != 0))
        .collect();
    let mut best: Option<ClCode> = match used.as_slice() {
        [] => return None,
        [only] => single_cl_code(*only),
        _ => None,
    };
    let table = suffix_table(hist)?;
    for hskip in [0u8, 2, 3] {
        let skipped = CODE_LENGTH_ORDER.iter().take(usize::from(hskip));
        if skipped.copied().any(|s| used.contains(&s)) {
            continue;
        }
        if let Some(c) = complete_cl_code(&table, hist, hskip)
            && best.is_none_or(|b| c.header_bits.saturating_add(c.data_bits) < total(&b))
        {
            best = Some(c);
        }
    }
    best
}

fn total(c: &ClCode) -> u64 {
    c.header_bits.saturating_add(c.data_bits)
}

/// The one-symbol code length code for symbol `only`.
fn single_cl_code(only: usize) -> Option<ClCode> {
    let pos = CODE_LENGTH_ORDER.iter().position(|&s| s == only)?;
    let hskip: u8 = if pos >= 3 {
        3
    } else if pos >= 2 {
        2
    } else {
        0
    };
    let mut lengths = [0u8; NUM_CODE_LENGTH_SYMBOLS];
    *lengths.get_mut(only)? = 3;
    let written = 18u64.saturating_sub(u64::from(hskip));
    Some(ClCode {
        lengths,
        bits: [0; NUM_CODE_LENGTH_SYMBOLS],
        hskip,
        last: 17,
        header_bits: 2u64.saturating_add(written.saturating_mul(2)),
        data_bits: 0,
    })
}

/// The best cost from state `s` at position `p`, given the row of `p + 1`.
fn best_cell(next: &[Cell; SUMS], s: usize, count: u64, rest_unused: bool) -> Cell {
    let mut best = UNREACHED;
    for len in 0..=5u8 {
        if len == 0 && count != 0 {
            continue;
        }
        let add = if len == 0 { 0 } else { SUMS >> len };
        let ns = s.saturating_add(add);
        let rest = if ns == SUMS && len != 0 && rest_unused {
            0
        } else if ns < SUMS {
            next.get(ns).map_or(u64::MAX, |c| c.cost)
        } else {
            u64::MAX
        };
        if rest == u64::MAX {
            continue;
        }
        let header = u64::from(CL_CODE_LENS.get(usize::from(len)).copied().unwrap_or(0));
        let cost = rest
            .saturating_add(header)
            .saturating_add(count.saturating_mul(u64::from(len)));
        if cost < best.cost {
            best = Cell { cost, len };
        }
    }
    best
}

/// The suffix table of `hist`.
fn suffix_table(hist: &[u32; NUM_CODE_LENGTH_SYMBOLS]) -> Option<Suffix> {
    let n = NUM_CODE_LENGTH_SYMBOLS;
    let mut cells: Suffix = checked::filled(n.saturating_add(1), [UNREACHED; SUMS])?;
    let mut rest_unused = true;
    for p in (0..n).rev() {
        let sym = *CODE_LENGTH_ORDER.get(p)?;
        let count = u64::from(*hist.get(sym)?);
        let next = *cells.get(p.saturating_add(1))?;
        let row = cells.get_mut(p)?;
        for (s, cell) in row.iter_mut().enumerate() {
            *cell = best_cell(&next, s, count, rest_unused);
        }
        rest_unused = rest_unused && count == 0;
    }
    Some(cells)
}

/// The best complete code length code starting at order position `hskip`.
fn complete_cl_code(
    table: &Suffix,
    hist: &[u32; NUM_CODE_LENGTH_SYMBOLS],
    hskip: u8,
) -> Option<ClCode> {
    let start = usize::from(hskip);
    let cost = table.get(start)?.first()?.cost;
    if cost == u64::MAX {
        return None;
    }
    let mut lengths = [0u8; NUM_CODE_LENGTH_SYMBOLS];
    let (mut s, mut p) = (0usize, start);
    let last = loop {
        let cell = table.get(p)?.get(s)?;
        let sym = *CODE_LENGTH_ORDER.get(p)?;
        *lengths.get_mut(sym)? = cell.len;
        if cell.len != 0 {
            s = s.saturating_add(SUMS >> cell.len);
        }
        if s >= SUMS {
            break p;
        }
        p = p.saturating_add(1);
    };
    let data_bits = lengths
        .iter()
        .zip(hist)
        .map(|(&l, &h)| u64::from(l).saturating_mul(u64::from(h)))
        .fold(0u64, u64::saturating_add);
    Some(ClCode {
        lengths,
        bits: lengths,
        hskip,
        last: u8::try_from(last).ok()?,
        header_bits: cost.saturating_sub(data_bits).saturating_add(2),
        data_bits,
    })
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

    #[test]
    fn cl_code_is_complete_and_no_worse() {
        let hist: [u32; 18] = [5, 0, 0, 0, 9, 30, 12, 3, 1, 0, 0, 0, 0, 0, 0, 0, 4, 2];
        let c = best_cl_code(&hist).unwrap();
        let kraft: u32 = c
            .lengths
            .iter()
            .filter(|&&l| l != 0)
            .map(|&l| 32 >> l)
            .sum();
        assert_eq!(kraft, 32);
        assert!(c.lengths.iter().zip(&hist).all(|(&l, &h)| h == 0 || l != 0));
        // One symbol: the one-symbol form costs 2 + 2 * 15 bits, but a
        // complete code with a spare symbol is cheaper here.
        let one = best_cl_code(&[0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert!(total(&one) <= 32);
        let late = best_cl_code(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 900, 0, 0]).unwrap();
        assert_eq!((late.data_bits, late.last), (0, 17));
        assert_eq!(best_cl_code(&[0; 18]), None);
    }

    #[test]
    fn ties_prefer_the_smaller_hskip_and_the_shorter_early_length() {
        // One used symbol (4, position 3 in the storage order). Lengths 1 and 1 for symbols 3 and
        // 4 with HSKIP 2 cost as much as symbols 0 and 4 with HSKIP 3; the smaller HSKIP is kept.
        let mut hist = [0u32; 18];
        hist[4] = 1;
        let c = best_cl_code(&hist).unwrap();
        assert_eq!((c.hskip, total(&c)), (2, 11));
        let mut want = [0u8; 18];
        want[3] = 1;
        want[4] = 1;
        assert_eq!(c.lengths, want);
        // Equal totals for different length assignments: the DP keeps the shorter length first.
        let hist: [u32; 18] = [0, 0, 4, 0, 0, 0, 4, 0, 6, 0, 6, 0, 0, 0, 0, 0, 3, 0];
        let c = best_cl_code(&hist).unwrap();
        assert_eq!(total(&c), 84);
        assert_eq!(c.hskip, 0);
        assert_eq!(
            c.lengths,
            [0, 0, 2, 0, 0, 0, 3, 0, 2, 0, 2, 0, 0, 0, 0, 0, 3, 0]
        );
    }

    #[test]
    fn one_symbol_codes_skip_by_storage_position() {
        // Storage order: 1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, ...
        for (only, hskip) in [
            (1usize, 0u8),
            (2, 0),
            (3, 2),
            (4, 3),
            (0, 3),
            (17, 3),
            (9, 3),
        ] {
            let c = single_cl_code(only).unwrap();
            assert_eq!(c.hskip, hskip, "symbol {only}");
            assert_eq!(c.lengths[only], 3);
            assert_eq!(c.lengths.iter().filter(|&&l| l != 0).count(), 1);
            assert_eq!(c.header_bits, 2 + 2 * (18 - u64::from(hskip)));
            assert_eq!((c.data_bits, c.last, c.bits), (0, 17, [0; 18]));
        }
        assert_eq!(single_cl_code(18), None);
    }
}
