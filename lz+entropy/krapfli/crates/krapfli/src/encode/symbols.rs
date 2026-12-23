// SPDX-License-Identifier: MIT
//! Mapping IR values to stream symbols, including the choices the format
//! leaves open: block type symbols, the count of the last block, and the
//! command symbol of a final insert-only command.

use crate::checked;
use crate::distance::DistanceParams;
use crate::error::Error;
use crate::interpret::validate::length_codes;
use crate::ir::{BlockSplit, Command, DistSymbol, PrefixCode};
use crate::prefix::symbol_cost;
use crate::tables::{BLOCK_LENGTH, COPY_LENGTH, CommandCode, INSERT_LENGTH, join_command};

/// A symbol together with its extra bits (count and value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Coded {
    pub(crate) symbol: u16,
    pub(crate) extra_bits: u32,
    pub(crate) extra: u32,
}

/// Command symbol plus insert and copy extra bits of a non-final command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommandSymbols {
    pub(crate) symbol: u16,
    pub(crate) insert: (u32, u32),
    pub(crate) copy: (u32, u32),
}

fn extra_of(
    table: &[crate::tables::CodeRange],
    code: u32,
    value: u32,
) -> Result<(u32, u32), Error> {
    let range = table
        .get(usize::try_from(code).map_err(|_| Error::Overflow)?)
        .ok_or(Error::InvalidIr("length code"))?;
    Ok((range.extra_bits, value.saturating_sub(range.base)))
}

/// Symbols of a command; for a final insert-only command `final_symbol` gives
/// the chosen command symbol (its copy extra bits are written as zero).
pub(crate) fn command_symbols(cmd: &Command, final_symbol: u16) -> Result<CommandSymbols, Error> {
    let (ins_code, copy_code) = length_codes(cmd)?;
    let insert = extra_of(&INSERT_LENGTH, ins_code, cmd.insert_len)?;
    if cmd.copy_len == 0 {
        let code = crate::tables::split_command(u32::from(final_symbol))
            .ok_or(Error::InvalidIr("final command symbol"))?;
        let copy_bits = COPY_LENGTH
            .get(usize::try_from(code.copy_code).map_err(|_| Error::Overflow)?)
            .map_or(0, |r| r.extra_bits);
        return Ok(CommandSymbols {
            symbol: final_symbol,
            insert,
            copy: (copy_bits, 0),
        });
    }
    let copy = extra_of(&COPY_LENGTH, copy_code, cmd.copy_len)?;
    let code = CommandCode {
        insert_code: ins_code,
        copy_code,
        implicit_distance: cmd.dist_symbol == DistSymbol::Implicit,
    };
    let symbol = join_command(code).ok_or(Error::InvalidIr("command symbol"))?;
    Ok(CommandSymbols {
        symbol: u16::try_from(symbol).map_err(|_| Error::Overflow)?,
        insert,
        copy,
    })
}

/// Distance symbol and extra bits of a command that reads a distance.
pub(crate) fn distance_symbol(cmd: &Command, params: DistanceParams) -> Result<Coded, Error> {
    match cmd.dist_symbol {
        DistSymbol::Cache(k) => Ok(Coded {
            symbol: u16::from(k),
            extra_bits: 0,
            extra: 0,
        }),
        DistSymbol::Explicit => {
            let (sym, extra_bits, extra) = params
                .encode(cmd.distance)
                .ok_or(Error::InvalidIr("distance not encodable"))?;
            Ok(Coded {
                symbol: u16::try_from(sym).map_err(|_| Error::Overflow)?,
                extra_bits,
                extra,
            })
        }
        DistSymbol::Implicit => Err(Error::InvalidIr("implicit distance has no symbol")),
    }
}

/// Command symbols usable for a final insert-only command with insert code
/// `ins_code`, with the number of copy extra bits each implies.
pub(crate) fn final_candidates(ins_code: u32) -> Vec<(u16, u32)> {
    let mut out = Vec::new();
    for copy_code in 0..24u32 {
        let extra = COPY_LENGTH
            .get(usize::try_from(copy_code).unwrap_or(usize::MAX))
            .map_or(0, |r| r.extra_bits);
        for implicit_distance in [true, false] {
            let code = CommandCode {
                insert_code: ins_code,
                copy_code,
                implicit_distance,
            };
            if let Some(sym) = join_command(code).and_then(|s| u16::try_from(s).ok()) {
                out.push((sym, extra));
            }
        }
    }
    out
}

/// Picks the final command symbol minimizing code length plus extra bits.
pub(crate) fn final_symbol_with_code(ins_code: u32, code: &PrefixCode) -> Option<u16> {
    final_candidates(ins_code)
        .into_iter()
        .filter_map(|(sym, extra)| {
            let len = symbol_cost(code, usize::from(sym))?;
            Some((u32::from(len).saturating_add(extra), sym))
        })
        .min()
        .map(|(_, sym)| sym)
}

/// Picks the final command symbol without a code: the zero-extra-bit
/// candidate that is already most frequent in `histogram`.
pub(crate) fn final_symbol_by_histogram(ins_code: u32, histogram: &[u32]) -> Option<u16> {
    final_candidates(ins_code)
        .into_iter()
        .filter(|&(_, extra)| extra == 0)
        .map(|(sym, _)| {
            let count = histogram.get(usize::from(sym)).copied().unwrap_or(0);
            (core::cmp::Reverse(count), sym)
        })
        .min()
        .map(|(_, sym)| sym)
}

/// Block switch symbols chosen for one category.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct SwitchPlan {
    /// Count of the first block.
    pub(crate) first_count: Coded,
    /// Type and count of every later block.
    pub(crate) switches: Vec<(u16, Coded)>,
}

impl Default for Coded {
    fn default() -> Self {
        Self {
            symbol: 0,
            extra_bits: 2,
            extra: 0,
        }
    }
}

/// Encodes block count `len` exactly.
fn exact_count(len: u32) -> Result<Coded, Error> {
    let (code, extra_bits, extra) = krapfli_verified::tables::block_count_encode(len);
    if code == krapfli_verified::tables::CODE_INVALID {
        return Err(Error::InvalidIr("block length"));
    }
    Ok(Coded {
        symbol: u16::try_from(code).map_err(|_| Error::Overflow)?,
        extra_bits,
        extra,
    })
}

/// Encodes the count of the last block: any value `>= len` works.
fn last_count(len: u32, code: Option<&PrefixCode>) -> Result<Coded, Error> {
    let Some(code) = code else {
        return exact_count(len.max(1));
    };
    let mut best: Option<(u32, Coded)> = None;
    for (i, range) in BLOCK_LENGTH.iter().enumerate() {
        if range.max() < len {
            continue;
        }
        let Some(bits) = symbol_cost(code, i) else {
            continue;
        };
        let cost = u32::from(bits).saturating_add(range.extra_bits);
        let coded = Coded {
            symbol: u16::try_from(i).map_err(|_| Error::Overflow)?,
            extra_bits: range.extra_bits,
            extra: len.saturating_sub(range.base),
        };
        if best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, coded));
        }
    }
    best.map(|(_, c)| c)
        .ok_or(Error::InvalidIr("block count code"))
}

/// Which block type symbol to prefer when no code prices them yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TypeOrder {
    /// Code 1 (previous type plus one), then 0 (the type before), then explicit.
    Next,
    /// Code 0, then 1, then explicit.
    Previous,
    /// Always the explicit type code.
    Explicit,
}

/// Chooses the block type symbol for switching to `block_type`.
fn type_symbol(
    block_type: u32,
    ring: [u32; 2],
    n: u32,
    code: Option<&PrefixCode>,
    order: TypeOrder,
) -> Result<u16, Error> {
    let mut options: Vec<u32> = checked::with_capacity(3);
    let next = ring[1].saturating_add(1).checked_rem(n) == Some(block_type);
    let previous = ring[0] == block_type;
    let implicit: [(bool, u32); 2] = match order {
        TypeOrder::Previous => [(previous, 0), (next, 1)],
        TypeOrder::Next | TypeOrder::Explicit => [(next, 1), (previous, 0)],
    };
    if order != TypeOrder::Explicit || code.is_some() {
        options.extend(implicit.iter().filter(|(ok, _)| *ok).map(|&(_, sym)| sym));
    }
    options.push(block_type.saturating_add(2));
    let pick = match code {
        None => options.first().copied(),
        Some(c) => options
            .iter()
            .filter_map(|&s| Some((symbol_cost(c, usize::try_from(s).ok()?)?, s)))
            .min()
            .map(|(_, s)| s),
    };
    let sym = pick.ok_or(Error::InvalidIr("block type code"))?;
    u16::try_from(sym).map_err(|_| Error::Overflow)
}

/// Plans the block switch symbols of a split with at least two block types.
pub(crate) fn plan_switches(
    split: &BlockSplit,
    codes: Option<(&PrefixCode, &PrefixCode)>,
) -> Result<SwitchPlan, Error> {
    plan_switches_ordered(split, codes, TypeOrder::Next)
}

/// As [`plan_switches`], with the symbol preference used without codes.
pub(crate) fn plan_switches_ordered(
    split: &BlockSplit,
    codes: Option<(&PrefixCode, &PrefixCode)>,
    order: TypeOrder,
) -> Result<SwitchPlan, Error> {
    let n = u32::from(split.num_types);
    let count_code = codes.map(|(_, c)| c);
    let blocks = split.lengths.len();
    let count_of = |i: usize, len: u32| -> Result<Coded, Error> {
        if i.saturating_add(1) >= blocks {
            last_count(len, count_code)
        } else {
            exact_count(len)
        }
    };
    let first_len = split.lengths.first().copied().unwrap_or(0);
    let mut plan = SwitchPlan {
        first_count: count_of(0, first_len)?,
        switches: checked::with_capacity(blocks.saturating_sub(1)),
    };
    let mut ring = [1u32, 0u32];
    for (i, (&t, &len)) in split.types.iter().zip(&split.lengths).enumerate().skip(1) {
        let block_type = u32::from(t);
        let sym = type_symbol(block_type, ring, n, codes.map(|(t, _)| t), order)?;
        ring = [ring[1], block_type];
        plan.switches.push((sym, count_of(i, len)?));
    }
    Ok(plan)
}

/// Iterates the block types of a split, one per symbol.
#[derive(Debug, Clone)]
pub(crate) struct SplitIter<'a> {
    split: &'a BlockSplit,
    block: usize,
    left: u32,
}

impl<'a> SplitIter<'a> {
    /// Starts at the first symbol.
    pub(crate) fn new(split: &'a BlockSplit) -> Self {
        Self {
            split,
            block: 0,
            left: split.lengths.first().copied().unwrap_or(0),
        }
    }

    /// Advances one symbol; returns its block type and, when the symbol
    /// starts a new block (other than the first), that block's index.
    pub(crate) fn next_symbol(&mut self) -> Result<(u8, Option<usize>), Error> {
        let mut started = None;
        if self.left == 0 {
            self.block = self.block.saturating_add(1);
            self.left = *self
                .split
                .lengths
                .get(self.block)
                .ok_or(Error::InvalidIr("block split too short"))?;
            started = Some(self.block);
        }
        self.left = self.left.saturating_sub(1);
        let t = *self
            .split
            .types
            .get(self.block)
            .ok_or(Error::InvalidIr("block split too short"))?;
        Ok((t, started))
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

    #[test]
    fn final_symbols() {
        let c = final_candidates(0);
        assert_eq!(c.len(), 16 + 24);
        assert!(c.contains(&(0, 0)));
        assert_eq!(final_candidates(10).len(), 24);
        let mut hist = vec![0u32; 704];
        hist[133] = 5;
        assert_eq!(final_symbol_by_histogram(0, &hist), Some(133));
        assert_eq!(final_symbol_by_histogram(0, &vec![0; 704]), Some(0));
        let mut lengths = vec![0u8; 704];
        lengths[130] = 1;
        lengths[200] = 1;
        let code = PrefixCode::Lengths(lengths);
        assert_eq!(final_symbol_with_code(0, &code), Some(130));
        assert_eq!(final_symbol_with_code(8, &code), None);
    }

    #[test]
    fn switch_plans() {
        let split = BlockSplit {
            num_types: 3,
            types: vec![0, 1, 0, 2],
            lengths: vec![5, 20, 1, 3],
        };
        let plan = plan_switches(&split, None).unwrap();
        assert_eq!(plan.first_count.symbol, 1);
        let syms: Vec<u16> = plan.switches.iter().map(|s| s.0).collect();
        // 0->1 is "last + 1"; 1->0 is "second last"; 0->2 is explicit 2 + 2 = 4.
        assert_eq!(syms, vec![1, 0, 4]);
        // The first switch (0 -> 1) is both "last + 1" and "second last" (1).
        let prev = plan_switches_ordered(&split, None, TypeOrder::Previous).unwrap();
        let syms: Vec<u16> = prev.switches.iter().map(|s| s.0).collect();
        assert_eq!(syms, vec![0, 0, 4]);
        let split2 = BlockSplit {
            num_types: 2,
            types: vec![0, 1, 0, 1],
            lengths: vec![1, 1, 1, 1],
        };
        let sym_of = |order| -> Vec<u16> {
            let p = plan_switches_ordered(&split2, None, order).unwrap();
            p.switches.iter().map(|s| s.0).collect()
        };
        // With two types every switch is both "last + 1" and "second last".
        assert_eq!(sym_of(TypeOrder::Next), vec![1, 1, 1]);
        assert_eq!(sym_of(TypeOrder::Previous), vec![0, 0, 0]);
        assert_eq!(sym_of(TypeOrder::Explicit), vec![3, 2, 3]);
        let mut it = SplitIter::new(&split);
        let types: Vec<(u8, Option<usize>)> = (0..29).map(|_| it.next_symbol().unwrap()).collect();
        assert_eq!(types[0], (0, None));
        assert_eq!(types[5], (1, Some(1)));
        assert_eq!(types[25], (0, Some(2)));
        assert_eq!(types[26], (2, Some(3)));
        assert!(it.next_symbol().is_err());
    }

    #[test]
    fn counts() {
        assert_eq!(
            exact_count(1).unwrap(),
            Coded {
                symbol: 0,
                extra_bits: 2,
                extra: 0
            }
        );
        assert!(exact_count(0).is_err());
        let mut l = vec![0u8; 26];
        l[25] = 1;
        l[3] = 1;
        let code = PrefixCode::Lengths(l);
        // Value 2 fits code 3 (13..=16) with 1 + 2 bits: cheapest available.
        let c = last_count(2, Some(&code)).unwrap();
        assert_eq!((c.symbol, c.extra), (3, 0));
        assert_eq!(last_count(17, Some(&code)).unwrap().symbol, 25);
        assert_eq!(last_count(0, None).unwrap().symbol, 0);
    }

    #[test]
    fn default_coded_and_switch_plan() {
        let c = Coded::default();
        assert_eq!((c.symbol, c.extra_bits, c.extra), (0, 2, 0));
        let plan = SwitchPlan::default();
        assert_eq!(plan.first_count, c);
        assert_eq!(plan.switches.len(), 0);
    }

    #[test]
    fn distance_symbols_by_kind() {
        let cmd = |distance, dist_symbol| Command {
            insert_len: 0,
            copy_len: 4,
            distance,
            dist_symbol,
        };
        let params = DistanceParams::default();
        let cached = distance_symbol(&cmd(7, DistSymbol::Cache(3)), params).unwrap();
        assert_eq!((cached.symbol, cached.extra_bits, cached.extra), (3, 0, 0));
        // Distance 1 is the first coded distance after the 16 short codes (one extra bit).
        let explicit = distance_symbol(&cmd(1, DistSymbol::Explicit), params).unwrap();
        assert_eq!(
            (explicit.symbol, explicit.extra_bits, explicit.extra),
            (16, 1, 0)
        );
        assert_eq!(
            distance_symbol(&cmd(0, DistSymbol::Explicit), params),
            Err(Error::InvalidIr("distance not encodable"))
        );
        assert_eq!(
            distance_symbol(&cmd(1, DistSymbol::Implicit), params),
            Err(Error::InvalidIr("implicit distance has no symbol"))
        );
    }

    #[test]
    fn last_block_count_may_end_exactly_at_a_range_maximum() {
        // Symbol 0 covers 1..=4. Only that symbol is codable, and a count of 4 still fits it.
        let only_first = PrefixCode::Single(0);
        let coded = last_count(4, Some(&only_first)).unwrap();
        assert_eq!((coded.symbol, coded.extra_bits, coded.extra), (0, 2, 3));
        // A count of 5 does not fit symbol 0, so the same code cannot express it.
        assert!(last_count(5, Some(&only_first)).is_err());
        // Without a code the exact count is written.
        let exact = last_count(4, None).unwrap();
        assert_eq!((exact.symbol, exact.extra), (0, 3));
        // The cheapest codable range wins: symbol 1 (5..=8) is cheaper than symbol 0 plus extras
        // when only symbol 1 has a one-bit code and symbol 0 a longer one.
        let code = PrefixCode::Lengths({
            let mut l = vec![0u8; 26];
            l[0] = 2;
            l[1] = 1;
            l[2] = 2;
            l
        });
        let coded = last_count(3, Some(&code)).unwrap();
        assert_eq!(coded.symbol, 1);
    }
}
