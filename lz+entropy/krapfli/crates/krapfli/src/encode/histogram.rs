// SPDX-License-Identifier: MIT
//! Symbol histograms of a compressed meta-block.

use crate::checked;
use crate::encode::symbols::{Coded, CommandSymbols, final_symbol_by_histogram};
use crate::encode::walk::{MetaBlockEnv, Visitor, walk};
use crate::error::Error;
use crate::interpret::validate::{length_codes, validate_structure};
use crate::ir::CompressedMetaBlock;
use crate::tables::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};

/// Symbol counts per prefix code of a compressed meta-block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Histograms {
    /// Literal counts per literal tree (index = literal context map value).
    pub literal: Vec<Vec<u32>>,
    /// Command symbol counts per command block type.
    pub command: Vec<Vec<u32>>,
    /// Distance symbol counts per distance tree (index = distance context map value).
    pub distance: Vec<Vec<u32>>,
    /// The command symbol used for a final insert-only command, if any.
    pub final_symbol: Option<u16>,
}

/// Number of trees addressed by a context map (largest value plus one).
#[must_use]
pub fn num_trees(map: &[u8]) -> usize {
    map.iter()
        .copied()
        .max()
        .map_or(1, |m| usize::from(m).saturating_add(1))
}

/// `rows` histograms of `columns` zero counts each.
fn zeroed_rows(rows: usize, columns: usize) -> Result<Vec<Vec<u32>>, Error> {
    let row = checked::filled(columns, 0u32).ok_or(Error::MemoryLimit)?;
    checked::filled(rows, row).ok_or(Error::MemoryLimit)
}

struct Counter<'h> {
    h: &'h mut Histograms,
    skip: Option<usize>,
    index: usize,
}

fn bump(table: &mut [Vec<u32>], tree: usize, symbol: usize) -> Result<(), Error> {
    let slot = table
        .get_mut(tree)
        .and_then(|t| t.get_mut(symbol))
        .ok_or(Error::InvalidIr("symbol outside its histogram"))?;
    *slot = slot.saturating_add(1);
    Ok(())
}

impl Visitor for Counter<'_> {
    fn switch(&mut self, _category: usize, _index: usize) -> Result<(), Error> {
        Ok(())
    }

    fn command(&mut self, block_type: u8, symbols: &CommandSymbols) -> Result<(), Error> {
        if self.skip != Some(self.index) {
            bump(
                &mut self.h.command,
                usize::from(block_type),
                usize::from(symbols.symbol),
            )?;
        }
        self.index = self.index.saturating_add(1);
        Ok(())
    }

    fn literal(&mut self, tree: u8, byte: u8) -> Result<(), Error> {
        bump(&mut self.h.literal, usize::from(tree), usize::from(byte))
    }

    fn distance(&mut self, tree: u8, coded: &Coded) -> Result<(), Error> {
        bump(
            &mut self.h.distance,
            usize::from(tree),
            usize::from(coded.symbol),
        )
    }
}

impl Histograms {
    /// Collects histograms, choosing the final insert-only command symbol by
    /// frequency (see [`Histograms::final_symbol`]).
    ///
    /// `env.data` must hold the decoded output up to the end of `mb`.
    ///
    /// # Errors
    /// [`Error::InvalidIr`] if `mb` violates a structural invariant.
    pub fn collect(mb: &CompressedMetaBlock, env: &MetaBlockEnv<'_>) -> Result<Self, Error> {
        Self::collect_with(mb, env, None)
    }

    /// Collects histograms with a given final command symbol, or chooses one
    /// by frequency when `final_symbol` is `None`.
    pub(crate) fn collect_with(
        mb: &CompressedMetaBlock,
        env: &MetaBlockEnv<'_>,
        final_symbol: Option<u16>,
    ) -> Result<Self, Error> {
        validate_structure(mb)?;
        let dist_alphabet =
            usize::try_from(mb.distance_params.alphabet_size()).map_err(|_| Error::Overflow)?;
        let mut h = Self {
            literal: zeroed_rows(num_trees(&mb.literal_context_map), NUM_LITERAL_SYMBOLS)?,
            command: zeroed_rows(usize::from(mb.command_split.num_types), NUM_COMMAND_SYMBOLS)?,
            distance: zeroed_rows(num_trees(&mb.distance_context_map), dist_alphabet)?,
            final_symbol,
        };
        let last = mb.commands.last().filter(|c| c.copy_len == 0);
        let skip = match (last, final_symbol) {
            (Some(_), None) => Some(mb.commands.len().saturating_sub(1)),
            _ => None,
        };
        let mut counter = Counter {
            h: &mut h,
            skip,
            index: 0,
        };
        walk(mb, env, final_symbol.unwrap_or(0), &mut counter)?;
        if let (Some(cmd), None) = (last, final_symbol) {
            let block_type = usize::from(mb.command_split.types.last().copied().unwrap_or(0));
            let (ins_code, _) = length_codes(cmd)?;
            let table = h.command.get(block_type).map_or(&[][..], Vec::as_slice);
            let sym = final_symbol_by_histogram(ins_code, table)
                .ok_or(Error::InvalidIr("final command"))?;
            bump(&mut h.command, block_type, usize::from(sym))?;
            h.final_symbol = Some(sym);
        }
        Ok(h)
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
    use crate::context::ContextMode;
    use crate::distance::DistanceParams;
    use crate::ir::{BlockSplit, Command, DistSymbol};

    #[test]
    fn tree_counts() {
        assert_eq!(num_trees(&[]), 1);
        assert_eq!(num_trees(&[0, 3, 1]), 4);
    }

    fn insert_only(data: &[u8]) -> CompressedMetaBlock {
        let n = u32::try_from(data.len()).unwrap();
        CompressedMetaBlock {
            commands: vec![Command {
                insert_len: n,
                copy_len: 0,
                distance: 0,
                dist_symbol: DistSymbol::Implicit,
            }],
            literals: data.to_vec(),
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(n),
            command_split: BlockSplit::single(1),
            distance_split: BlockSplit::single(0),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        }
    }

    #[test]
    fn the_final_insert_only_command_is_counted_once() {
        let data = b"abcabc";
        let mb = insert_only(data);
        let env = MetaBlockEnv {
            data,
            start: 0,
            window_bits: 16,
        };
        let h = Histograms::collect(&mb, &env).unwrap();
        let total: u32 = h.command.iter().flatten().sum();
        assert_eq!(total, 1);
        let sym = h.final_symbol.unwrap();
        assert_eq!(h.command[0][usize::from(sym)], 1);
        assert_eq!(h.literal.iter().flatten().sum::<u32>(), 6);
        // A given final symbol is used as is.
        let h = Histograms::collect_with(&mb, &env, Some(sym)).unwrap();
        assert_eq!(h.command.iter().flatten().sum::<u32>(), 1);
        assert_eq!(h.command[0][usize::from(sym)], 1);
    }
}
