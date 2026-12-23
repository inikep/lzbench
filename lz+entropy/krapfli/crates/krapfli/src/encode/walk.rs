// SPDX-License-Identifier: MIT
//! A single traversal of a compressed meta-block in stream order, shared by
//! histogram collection and bit emission so both see identical symbols.

use crate::context::literal_context;
use crate::encode::symbols::{Coded, CommandSymbols, SplitIter, command_symbols, distance_symbol};
use crate::error::Error;
use crate::exec::{dictionary_reference_len, max_backward_distance};
use crate::interpret::validate::has_explicit_distance;
use crate::ir::CompressedMetaBlock;

/// The decoded output surrounding a meta-block, needed for literal contexts.
#[derive(Debug, Clone, Copy)]
pub struct MetaBlockEnv<'a> {
    /// Decoded stream output, at least up to the end of this meta-block.
    pub data: &'a [u8],
    /// Offset in `data` where this meta-block's output starts.
    pub start: usize,
    /// Window size exponent of the stream.
    pub window_bits: u8,
}

/// Receives the symbols of a meta-block in stream order.
pub(crate) trait Visitor {
    /// A block switch for `category` (0 literal, 1 command, 2 distance) into block `index`.
    fn switch(&mut self, category: usize, index: usize) -> Result<(), Error>;
    /// A command symbol in command block type `block_type`.
    fn command(&mut self, block_type: u8, symbols: &CommandSymbols) -> Result<(), Error>;
    /// A literal coded with literal tree `tree`.
    fn literal(&mut self, tree: u8, byte: u8) -> Result<(), Error>;
    /// A distance symbol coded with distance tree `tree`.
    fn distance(&mut self, tree: u8, coded: &Coded) -> Result<(), Error>;
}

/// Mutable traversal state.
struct Cursor<'a> {
    literal: SplitIter<'a>,
    command: SplitIter<'a>,
    distance: SplitIter<'a>,
    pos: usize,
    lit: usize,
}

/// Walks every symbol of `mb`; `final_symbol` is the command symbol used for
/// a final insert-only command.
pub(crate) fn walk<V: Visitor>(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    final_symbol: u16,
    v: &mut V,
) -> Result<(), Error> {
    let max_backward = max_backward_distance(env.window_bits)?;
    let mut cur = Cursor {
        literal: SplitIter::new(&mb.literal_split),
        command: SplitIter::new(&mb.command_split),
        distance: SplitIter::new(&mb.distance_split),
        pos: env.start,
        lit: 0,
    };
    for cmd in &mb.commands {
        let (cmd_type, started) = cur.command.next_symbol()?;
        if let Some(index) = started {
            v.switch(1, index)?;
        }
        v.command(cmd_type, &command_symbols(cmd, final_symbol)?)?;
        walk_literals(mb, env, &mut cur, cmd.insert_len, v)?;
        if cmd.copy_len == 0 {
            continue;
        }
        if has_explicit_distance(cmd) {
            let (dist_type, started) = cur.distance.next_symbol()?;
            if let Some(index) = started {
                v.switch(2, index)?;
            }
            let ctx = crate::tables::distance_context(cmd.copy_len);
            let at = usize::from(dist_type).saturating_mul(4).saturating_add(ctx);
            let tree = *mb
                .distance_context_map
                .get(at)
                .ok_or(Error::InvalidIr("distance context map size"))?;
            v.distance(tree, &distance_symbol(cmd, mb.distance_params)?)?;
        }
        let pos32 = u32::try_from(cur.pos).unwrap_or(u32::MAX);
        let max_distance = pos32.min(max_backward);
        let produced = if cmd.distance > max_distance {
            dictionary_reference_len(cmd.copy_len, cmd.distance, max_distance)?
        } else {
            usize::try_from(cmd.copy_len).map_err(|_| Error::Overflow)?
        };
        cur.pos = cur.pos.checked_add(produced).ok_or(Error::Overflow)?;
    }
    Ok(())
}

fn walk_literals<V: Visitor>(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    cur: &mut Cursor<'_>,
    count: u32,
    v: &mut V,
) -> Result<(), Error> {
    for _ in 0..count {
        let (lit_type, started) = cur.literal.next_symbol()?;
        if let Some(index) = started {
            v.switch(0, index)?;
        }
        let mode = *mb
            .context_modes
            .get(usize::from(lit_type))
            .ok_or(Error::InvalidIr("context modes"))?;
        let p1 = cur
            .pos
            .checked_sub(1)
            .and_then(|i| env.data.get(i))
            .copied()
            .unwrap_or(0);
        let p2 = cur
            .pos
            .checked_sub(2)
            .and_then(|i| env.data.get(i))
            .copied()
            .unwrap_or(0);
        let ctx = usize::from(literal_context(mode, p1, p2));
        let at = usize::from(lit_type).saturating_mul(64).saturating_add(ctx);
        let tree = *mb
            .literal_context_map
            .get(at)
            .ok_or(Error::InvalidIr("literal context map size"))?;
        let byte = *mb
            .literals
            .get(cur.lit)
            .ok_or(Error::InvalidIr("literal count"))?;
        v.literal(tree, byte)?;
        cur.lit = cur.lit.saturating_add(1);
        cur.pos = cur.pos.saturating_add(1);
    }
    Ok(())
}
