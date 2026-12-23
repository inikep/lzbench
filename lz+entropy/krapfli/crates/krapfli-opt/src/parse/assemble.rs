// SPDX-License-Identifier: MIT
//! Turns a parse (a list of commands with positions) into a complete meta-block
//! by translating the block splits and context maps of the original by position.

use super::layout::Layout;
use crate::checked;
use crate::types::Error;
use krapfli::ir::{BlockSplit, Command, CompressedMetaBlock, DistSymbol};

/// One command of a new parse together with its position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Planned {
    /// The command.
    pub(super) cmd: Command,
    /// Relative position where its insert starts.
    pub(super) start: usize,
    /// Bytes produced by its copy part.
    pub(super) out: usize,
}

/// Run-length encoded block type sequence.
#[derive(Default)]
struct Runs {
    types: Vec<u8>,
    lengths: Vec<u32>,
}

impl Runs {
    fn push(&mut self, t: u8) {
        if self.types.last() == Some(&t)
            && let Some(len) = self.lengths.last_mut()
        {
            *len = len.saturating_add(1);
            return;
        }
        self.types.push(t);
        self.lengths.push(1);
    }

    /// Renumbers types by first appearance; returns the split and the old type
    /// of every new type.
    fn compact(self) -> (BlockSplit, Vec<u8>) {
        if self.types.is_empty() {
            return (BlockSplit::single(0), Vec::from([0]));
        }
        let mut new_of = [u8::MAX; 256];
        let mut olds: Vec<u8> = Vec::new();
        let mut types = checked::with_capacity(self.types.len());
        for &t in &self.types {
            let slot = new_of.get_mut(usize::from(t));
            let id = match slot {
                Some(v) if *v != u8::MAX => *v,
                Some(v) => {
                    let id = u8::try_from(olds.len()).unwrap_or(u8::MAX);
                    *v = id;
                    olds.push(t);
                    id
                }
                None => 0,
            };
            types.push(id);
        }
        let num_types = u16::try_from(olds.len()).unwrap_or(1).max(1);
        let split = BlockSplit {
            num_types,
            types,
            lengths: self.lengths,
        };
        (split, olds)
    }
}

/// Rows `old` of a context map with `width` entries per block type, in order.
fn remap_rows(map: &[u8], width: usize, olds: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = checked::with_capacity(olds.len().saturating_mul(width));
    for &old in olds {
        let lo = usize::from(old).saturating_mul(width);
        let row = map
            .get(lo..lo.saturating_add(width))
            .ok_or(Error::InvariantViolated("context map row"))?;
        out.extend_from_slice(row);
    }
    Ok(out)
}

/// Builds the meta-block for `plan` over `bytes` (the meta-block's output),
/// taking distance parameters, context modes, and maps from `orig` and block
/// types from `lay` (the layout of `orig`).
pub(super) fn assemble(
    orig: &CompressedMetaBlock,
    lay: &Layout,
    bytes: &[u8],
    plan: &[Planned],
) -> Result<CompressedMetaBlock, Error> {
    let mut lit = Runs::default();
    let mut cmd = Runs::default();
    let mut dist = Runs::default();
    let mut literals = checked::with_capacity(bytes.len());
    for p in plan {
        let ins = usize::try_from(p.cmd.insert_len).map_err(|_| Error::InvariantViolated("ins"))?;
        let copy_at = p.start.saturating_add(ins);
        cmd.push(lay.cmd_type.get(p.start).copied().unwrap_or(0));
        let lits = bytes
            .get(p.start..copy_at)
            .ok_or(Error::InvariantViolated("literal range"))?;
        literals.extend_from_slice(lits);
        for q in p.start..copy_at {
            lit.push(lay.lit_type.get(q).copied().unwrap_or(0));
        }
        if p.cmd.copy_len != 0 && p.cmd.dist_symbol != DistSymbol::Implicit {
            dist.push(lay.dist_type.get(copy_at).copied().unwrap_or(0));
        }
    }
    let (literal_split, lit_olds) = lit.compact();
    let (command_split, _) = cmd.compact();
    let (distance_split, dist_olds) = dist.compact();
    let context_modes = lit_olds
        .iter()
        .map(|&t| orig.context_modes.get(usize::from(t)).copied())
        .collect::<Option<Vec<_>>>()
        .ok_or(Error::InvariantViolated("context modes"))?;
    Ok(CompressedMetaBlock {
        commands: plan.iter().map(|p| p.cmd).collect(),
        literals,
        distance_params: orig.distance_params,
        literal_split,
        command_split,
        distance_split,
        context_modes,
        literal_context_map: remap_rows(&orig.literal_context_map, 64, &lit_olds)?,
        distance_context_map: remap_rows(&orig.distance_context_map, 4, &dist_olds)?,
        codes: None,
    })
}
