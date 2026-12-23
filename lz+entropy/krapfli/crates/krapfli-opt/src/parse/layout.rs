// SPDX-License-Identifier: MIT
//! Position-based view of a meta-block: which block type of each category is
//! in effect at every output position, and the output length.

use super::codes::dictionary_len;
use crate::checked;
use crate::types::Error;
use krapfli::MetaBlockEnv;
use krapfli::ir::{BlockSplit, Command, CompressedMetaBlock, DistSymbol};

/// Walks a block split symbol by symbol.
pub(super) struct SplitCursor<'a> {
    split: &'a BlockSplit,
    block: usize,
    left: u32,
}

impl<'a> SplitCursor<'a> {
    pub(super) fn new(split: &'a BlockSplit) -> Self {
        Self {
            split,
            block: 0,
            left: split.lengths.first().copied().unwrap_or(0),
        }
    }

    /// Block type of the next symbol (the last type once the split is exhausted).
    pub(super) fn next_type(&mut self) -> u8 {
        while self.left == 0 && self.block.saturating_add(1) < self.split.lengths.len() {
            self.block = self.block.saturating_add(1);
            self.left = self.split.lengths.get(self.block).copied().unwrap_or(0);
        }
        self.left = self.left.saturating_sub(1);
        self.split.types.get(self.block).copied().unwrap_or(0)
    }
}

/// Block types in effect at every position of a meta-block.
#[derive(Debug, Clone)]
pub(super) struct Layout {
    /// Output length of the meta-block.
    pub(super) n: usize,
    /// Literal block type in effect at each position.
    pub(super) lit_type: Vec<u8>,
    /// Command block type in effect at each position.
    pub(super) cmd_type: Vec<u8>,
    /// Distance block type in effect at each position.
    pub(super) dist_type: Vec<u8>,
}

/// Unset marker while building the per-position arrays.
const UNSET: u8 = u8::MAX;

/// Maximum backward distance at relative position `pos` of the meta-block.
pub(super) fn max_distance(env: &MetaBlockEnv<'_>, window_max: u32, pos: usize) -> u32 {
    let abs = env.start.saturating_add(pos);
    u32::try_from(abs).unwrap_or(u32::MAX).min(window_max)
}

/// Largest backward distance of the window.
pub(super) fn window_max(window_bits: u8) -> Result<u32, Error> {
    if !(10..=24).contains(&window_bits) {
        return Err(Error::Core(krapfli::Error::InvalidWindowBits));
    }
    Ok((1u32 << window_bits).saturating_sub(16))
}

/// Bytes produced by the copy part of `cmd` at relative position `pos`.
pub(super) fn copy_output(
    cmd: &Command,
    env: &MetaBlockEnv<'_>,
    window: u32,
    pos: usize,
) -> Result<usize, Error> {
    if cmd.copy_len == 0 {
        return Ok(0);
    }
    let max = max_distance(env, window, pos);
    if cmd.distance > max {
        let offset = cmd.distance.saturating_sub(max).saturating_sub(1);
        return dictionary_len(cmd.copy_len, offset)
            .ok_or(Error::InvariantViolated("invalid dictionary reference"));
    }
    usize::try_from(cmd.copy_len).map_err(|_| Error::InvariantViolated("copy length"))
}

/// Writes `value` at `pos` of `arr` when inside.
fn mark(arr: &mut [u8], pos: usize, value: u8) {
    if let Some(slot) = arr.get_mut(pos) {
        *slot = value;
    }
}

/// Replaces unset entries by the previous set value (0 before the first).
fn fill_forward(arr: &mut [u8]) {
    let mut cur = 0u8;
    for v in arr.iter_mut() {
        if *v == UNSET {
            *v = cur;
        } else {
            cur = *v;
        }
    }
}

impl Layout {
    /// Computes the layout of `mb`.
    pub(super) fn of(mb: &CompressedMetaBlock, env: &MetaBlockEnv<'_>) -> Result<Self, Error> {
        let window = window_max(env.window_bits)?;
        let n = output_len(mb, env, window)?;
        let mut lay = Self {
            n,
            lit_type: checked::filled(n, UNSET)?,
            cmd_type: checked::filled(n, UNSET)?,
            dist_type: checked::filled(n, UNSET)?,
        };
        let mut lit = SplitCursor::new(&mb.literal_split);
        let mut cmd_cur = SplitCursor::new(&mb.command_split);
        let mut dist = SplitCursor::new(&mb.distance_split);
        let mut pos = 0usize;
        for cmd in &mb.commands {
            mark(&mut lay.cmd_type, pos, cmd_cur.next_type());
            for _ in 0..cmd.insert_len {
                mark(&mut lay.lit_type, pos, lit.next_type());
                pos = pos.saturating_add(1);
            }
            if cmd.copy_len != 0 && cmd.dist_symbol != DistSymbol::Implicit {
                mark(&mut lay.dist_type, pos, dist.next_type());
            }
            pos = pos.saturating_add(copy_output(cmd, env, window, pos)?);
        }
        fill_forward(&mut lay.lit_type);
        fill_forward(&mut lay.cmd_type);
        fill_forward(&mut lay.dist_type);
        Ok(lay)
    }
}

/// Output length of `mb` (dictionary references count their transformed length).
pub(super) fn output_len(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    window: u32,
) -> Result<usize, Error> {
    let mut pos = 0usize;
    for cmd in &mb.commands {
        let ins =
            usize::try_from(cmd.insert_len).map_err(|_| Error::InvariantViolated("insert"))?;
        pos = pos.saturating_add(ins);
        pos = pos.saturating_add(copy_output(cmd, env, window, pos)?);
    }
    Ok(pos)
}

/// The static dictionary references of `mb`: (relative position, output length,
/// word length, word offset).
pub(super) fn dictionary_refs(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
) -> Result<Vec<(usize, u32, u32, u32)>, Error> {
    let window = window_max(env.window_bits)?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    for cmd in &mb.commands {
        let ins =
            usize::try_from(cmd.insert_len).map_err(|_| Error::InvariantViolated("insert"))?;
        pos = pos.saturating_add(ins);
        let produced = copy_output(cmd, env, window, pos)?;
        let max = max_distance(env, window, pos);
        if cmd.copy_len != 0 && cmd.distance > max {
            let offset = cmd.distance.saturating_sub(max).saturating_sub(1);
            let len = u32::try_from(produced).map_err(|_| Error::InvariantViolated("len"))?;
            out.push((pos, len, cmd.copy_len, offset));
        }
        pos = pos.saturating_add(produced);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exhausted_split_keeps_its_last_type() {
        let split = BlockSplit {
            num_types: 3,
            types: Vec::from([1, 2]),
            lengths: Vec::from([1, 2]),
        };
        let mut cursor = SplitCursor::new(&split);
        let types: Vec<u8> = (0..5).map(|_| cursor.next_type()).collect();
        assert_eq!(types, [1, 2, 2, 2, 2]);
    }

    #[test]
    fn a_copy_at_the_largest_backward_distance_is_no_dictionary_reference() {
        use krapfli::ir::{Command, ContextMode, DistSymbol, DistanceParams};
        let command = |distance| CompressedMetaBlock {
            commands: Vec::from([Command {
                insert_len: 4,
                copy_len: 4,
                distance,
                dist_symbol: DistSymbol::Explicit,
            }]),
            literals: b"abcd".to_vec(),
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(4),
            command_split: BlockSplit::single(1),
            distance_split: BlockSplit::single(1),
            context_modes: Vec::from([ContextMode::Lsb6]),
            literal_context_map: Vec::from([0; 64]),
            distance_context_map: Vec::from([0; 4]),
            codes: None,
        };
        let env = MetaBlockEnv {
            data: b"abcdabcd",
            start: 0,
            window_bits: 16,
        };
        // Four bytes are behind the copy, so 4 is a backward distance and 5
        // is the first dictionary word.
        assert_eq!(dictionary_refs(&command(4), &env).unwrap(), []);
        assert_eq!(dictionary_refs(&command(5), &env).unwrap(), [(4, 4, 4, 0)]);
    }
}
