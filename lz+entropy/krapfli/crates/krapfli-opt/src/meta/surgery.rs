// SPDX-License-Identifier: MIT
//! Merging two adjacent compressed meta-blocks into one, and splitting one
//! into two, without changing the decoded bytes.
//!
//! Both operations keep every command's distance value and symbol: the
//! distance cache and the maximum backward distance (which places static
//! dictionary references) depend only on absolute stream positions, which do
//! not move. The entropy structure (block splits, context modes, context
//! maps) is carried over: a merge unions the two structures (the second
//! meta-block's block types and trees come after the first's), a split keeps
//! the part of each split on its side. The result is therefore close in
//! cost to the input, and the entropy optimizer can improve it from there.

use super::runs::{Runs, compact_trees, finish_split, num_trees, pick_rows};
use crate::checked;
use krapfli::MetaBlockEnv;
use krapfli::ir::{Command, CompressedMetaBlock, ContextMode, DistSymbol, DistanceParams};
use krapfli::tables::{INSERT_LENGTH, find_code};
use krapfli::{dictionary, transform};

/// Context map row width of literal and distance block types.
const LITERAL_ROW: usize = 64;
/// Distance context map row width.
const DISTANCE_ROW: usize = 4;
/// First insert length code that cannot use the implicit distance.
const FIRST_LONG_INSERT_CODE: usize = 8;

/// A meta-block whose structure uses wide labels (see [`Runs`]).
#[derive(Debug, Clone)]
struct Wide {
    commands: Vec<Command>,
    literals: Vec<u8>,
    params: DistanceParams,
    lit: Runs,
    cmd: Runs,
    dist: Runs,
    modes: Vec<ContextMode>,
    lit_map: Vec<u16>,
    dist_map: Vec<u16>,
}

impl Wide {
    fn of(mb: &CompressedMetaBlock) -> Self {
        Self {
            commands: mb.commands.clone(),
            literals: mb.literals.clone(),
            params: mb.distance_params,
            lit: Runs::of(&mb.literal_split),
            cmd: Runs::of(&mb.command_split),
            dist: Runs::of(&mb.distance_split),
            modes: mb.context_modes.clone(),
            lit_map: mb
                .literal_context_map
                .iter()
                .map(|&t| u16::from(t))
                .collect(),
            dist_map: mb
                .distance_context_map
                .iter()
                .map(|&t| u16::from(t))
                .collect(),
        }
    }

    /// The valid meta-block: types renumbered, trees compacted, codes cleared.
    fn finish(self) -> CompressedMetaBlock {
        let (literal_split, lit_old) = finish_split(&self.lit);
        let (command_split, _) = finish_split(&self.cmd);
        let (distance_split, dist_old) = finish_split(&self.dist);
        let fallback = self.modes.first().copied().unwrap_or(ContextMode::Lsb6);
        let context_modes = lit_old
            .iter()
            .map(|&o| self.modes.get(usize::from(o)).copied().unwrap_or(fallback))
            .collect();
        CompressedMetaBlock {
            commands: self.commands,
            literals: self.literals,
            distance_params: self.params,
            literal_split,
            command_split,
            distance_split,
            context_modes,
            literal_context_map: compact_trees(&pick_rows(&self.lit_map, LITERAL_ROW, &lit_old)),
            distance_context_map: compact_trees(&pick_rows(
                &self.dist_map,
                DISTANCE_ROW,
                &dist_old,
            )),
            codes: None,
        }
    }
}

/// True when the command reads a distance symbol from the stream.
fn reads_distance(cmd: &Command) -> bool {
    cmd.copy_len != 0 && cmd.dist_symbol != DistSymbol::Implicit
}

/// True when every explicit distance of `blocks` is encodable under `params`.
fn encodes_all(params: DistanceParams, blocks: &[&CompressedMetaBlock]) -> bool {
    blocks.iter().all(|mb| {
        mb.commands.iter().all(|c| {
            c.copy_len == 0
                || c.dist_symbol != DistSymbol::Explicit
                || params.encode(c.distance).is_some()
        })
    })
}

/// Distance parameters for the merge of `a` and `b`: the first of `a`'s,
/// `b`'s, and the default that encodes every explicit distance of both.
fn unified_params(a: &CompressedMetaBlock, b: &CompressedMetaBlock) -> Option<DistanceParams> {
    [
        a.distance_params,
        b.distance_params,
        DistanceParams::default(),
    ]
    .into_iter()
    .find(|&p| encodes_all(p, &[a, b]))
}

/// Merges `a` and the meta-block `b` that follows it into one meta-block
/// that decodes to the same bytes from the same distance cache.
///
/// A final insert-only command of `a` is fused into the first command of
/// `b` (an implicit distance that the longer insert can no longer use
/// becomes the equivalent short code 0). Returns `None` when the fused
/// insert length is not encodable or no distance parameters encode every
/// distance. The caller checks the total length limit.
#[must_use]
pub fn merge(a: &CompressedMetaBlock, b: &CompressedMetaBlock) -> Option<CompressedMetaBlock> {
    if b.commands.is_empty() {
        return Some(a.clone());
    }
    if a.commands.is_empty() {
        return Some(b.clone());
    }
    let params = unified_params(a, b)?;
    let mut wa = Wide::of(a);
    let mut wb = Wide::of(b);
    wb.params = params;
    if a.commands.last().is_some_and(|c| c.copy_len == 0) {
        fuse_tail(&mut wa, &mut wb)?;
    }
    wb.lit.offset(a.literal_split.num_types);
    wb.cmd.offset(a.command_split.num_types);
    wb.dist.offset(a.distance_split.num_types);
    let lit_trees = num_trees(&a.literal_context_map);
    let dist_trees = num_trees(&a.distance_context_map);
    wa.lit_map
        .truncate(usize::from(a.literal_split.num_types).saturating_mul(LITERAL_ROW));
    wa.dist_map
        .truncate(usize::from(a.distance_split.num_types).saturating_mul(DISTANCE_ROW));
    wa.modes.truncate(usize::from(a.literal_split.num_types));
    wa.lit_map
        .extend(wb.lit_map.iter().map(|&t| t.saturating_add(lit_trees)));
    wa.dist_map
        .extend(wb.dist_map.iter().map(|&t| t.saturating_add(dist_trees)));
    wa.modes.extend_from_slice(&wb.modes);
    wa.commands.extend_from_slice(&wb.commands);
    wa.literals.extend_from_slice(&wb.literals);
    wa.lit.append(&wb.lit);
    wa.cmd.append(&wb.cmd);
    wa.dist.append(&wb.dist);
    wa.params = params;
    Some(wa.finish())
}

/// Removes the final insert-only command of `wa` and adds its insert length
/// to the first command of `wb`.
fn fuse_tail(wa: &mut Wide, wb: &mut Wide) -> Option<()> {
    let tail = wa.commands.pop()?;
    wa.cmd.trim_last();
    let first = wb.commands.first_mut()?;
    let insert_len = first.insert_len.checked_add(tail.insert_len)?;
    let code = find_code(&INSERT_LENGTH, insert_len)?;
    first.insert_len = insert_len;
    if first.dist_symbol == DistSymbol::Implicit
        && first.copy_len != 0
        && code >= FIRST_LONG_INSERT_CODE
    {
        first.dist_symbol = DistSymbol::Cache(0);
        wb.dist.grow_front(0);
    }
    Some(())
}

/// Output bytes of the copy of `cmd` at absolute position `pos` under the
/// largest backward distance `window` (a static dictionary reference
/// produces its transformed word, possibly nothing).
fn copy_output(cmd: &Command, pos: usize, window: u32) -> Option<usize> {
    let max = u32::try_from(pos).unwrap_or(u32::MAX).min(window);
    if cmd.distance <= max {
        return usize::try_from(cmd.copy_len).ok();
    }
    let offset = cmd.distance.checked_sub(max)?.checked_sub(1)?;
    let bits = dictionary::size_bits(cmd.copy_len)?;
    let id = offset.checked_shr(bits)?;
    transform::transformed_len(usize::try_from(cmd.copy_len).ok()?, id)
}

/// Output length of the first `at` commands of `mb` (which starts at
/// `env.start`), or `None` if the last of them produces nothing (a meta-block
/// may not end with such a command).
#[must_use]
pub fn head_len(mb: &CompressedMetaBlock, at: usize, env: &MetaBlockEnv<'_>) -> Option<usize> {
    let window = 1u32
        .checked_shl(u32::from(env.window_bits.min(24)))
        .map_or(0, |w| w.saturating_sub(16));
    let mut pos = env.start;
    let mut produced = false;
    for cmd in mb.commands.get(..at)? {
        pos = pos.checked_add(usize::try_from(cmd.insert_len).ok()?)?;
        if cmd.copy_len == 0 {
            // Insert-only: the insert is already counted and there is no copy to add.
            produced = cmd.insert_len > 0;
        } else {
            let copied = copy_output(cmd, pos, window)?;
            pos = pos.checked_add(copied)?;
            produced = copied > 0;
        }
    }
    produced.then(|| pos.saturating_sub(env.start))
}

/// Splits `mb` (which starts at `env.start`) before command `at`
/// (`0 < at < commands.len()`) into two meta-blocks that decode, in order,
/// to the same bytes. Returns the halves and the output length of the first,
/// or `None` for an out-of-range `at` or when the first half would end with
/// a command that produces nothing.
#[must_use]
pub fn split(
    mb: &CompressedMetaBlock,
    at: usize,
    env: &MetaBlockEnv<'_>,
) -> Option<(CompressedMetaBlock, CompressedMetaBlock, usize)> {
    if at == 0 || at >= mb.commands.len() {
        return None;
    }
    let left_len = head_len(mb, at, env)?;
    let (head, tail) = mb.commands.split_at_checked(at)?;
    let lits = checked::sum_u64(head.iter().map(|c| u64::from(c.insert_len)))?;
    let dists = head.iter().filter(|c| reads_distance(c)).count();
    let lit_at = usize::try_from(lits).ok()?;
    let (lit_l, lit_r) = mb.literals.split_at_checked(lit_at)?;
    let w = Wide::of(mb);
    let (l_lit, r_lit) = w.lit.cut(lits);
    let (l_cmd, r_cmd) = w.cmd.cut(u64::try_from(at).ok()?);
    let (l_dist, r_dist) = w.dist.cut(u64::try_from(dists).ok()?);
    let left = Wide {
        commands: head.to_vec(),
        literals: lit_l.to_vec(),
        lit: l_lit,
        cmd: l_cmd,
        dist: l_dist,
        ..w.clone()
    };
    let right = Wide {
        commands: tail.to_vec(),
        literals: lit_r.to_vec(),
        lit: r_lit,
        cmd: r_cmd,
        dist: r_dist,
        ..w
    };
    Some((left.finish(), right.finish(), left_len))
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
mod tests {
    use super::*;
    use krapfli::ir::BlockSplit;

    fn cmd(insert_len: u32, copy_len: u32, distance: u32, dist_symbol: DistSymbol) -> Command {
        Command {
            insert_len,
            copy_len,
            distance,
            dist_symbol,
        }
    }

    fn block(commands: Vec<Command>, literals: usize) -> CompressedMetaBlock {
        let n = u32::try_from(commands.len()).unwrap();
        let d = u32::try_from(commands.iter().filter(|c| reads_distance(c)).count()).unwrap();
        CompressedMetaBlock {
            commands,
            literals: vec![b'a'; literals],
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(u32::try_from(literals).unwrap()),
            command_split: BlockSplit::single(n),
            distance_split: BlockSplit::single(d),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        }
    }

    #[test]
    fn merge_unions_types_and_trees() {
        let mut a = block(vec![cmd(2, 4, 1, DistSymbol::Explicit)], 2);
        a.literal_split = BlockSplit {
            num_types: 2,
            types: vec![0, 1],
            lengths: vec![1, 1],
        };
        a.context_modes = vec![ContextMode::Lsb6, ContextMode::Utf8];
        a.literal_context_map = [vec![0; 64], vec![1; 64]].concat();
        let b = block(vec![cmd(3, 0, 0, DistSymbol::Implicit)], 3);
        let m = merge(&a, &b).unwrap();
        assert_eq!(m.literal_split.num_types, 3);
        assert_eq!(m.literal_split.types, vec![0, 1, 2]);
        assert_eq!(m.literal_split.lengths, vec![1, 1, 3]);
        assert_eq!(m.context_modes.len(), 3);
        assert_eq!(m.literal_context_map.get(128), Some(&2));
        assert_eq!(m.command_split.types, vec![0, 1]);
        assert_eq!(m.distance_split.total(), 1);
    }

    #[test]
    fn degenerate_inputs() {
        let a = block(vec![cmd(2, 4, 1, DistSymbol::Explicit)], 2);
        let empty = block(Vec::new(), 0);
        assert_eq!(merge(&a, &empty), Some(a.clone()));
        assert_eq!(merge(&empty, &a), Some(a.clone()));
        let env = MetaBlockEnv {
            data: &[],
            start: 0,
            window_bits: 16,
        };
        assert!(split(&a, 0, &env).is_none());
        assert!(split(&a, 1, &env).is_none());
        let two = block(
            vec![
                cmd(2, 4, 1, DistSymbol::Explicit),
                cmd(1, 0, 0, DistSymbol::Implicit),
            ],
            3,
        );
        let (l, r, len) = split(&two, 1, &env).unwrap();
        assert_eq!((l.commands.len(), r.commands.len(), len), (1, 1, 6));
        assert_eq!(r.distance_split.types.len(), 0);
    }

    #[test]
    fn merged_distance_params_encode_every_explicit_distance() {
        // 2^27 needs more than 24 extra bits with fewer than 2 postfix bits.
        let far = 1 << 27;
        let wide = DistanceParams::new(3, 0).unwrap();
        let near = DistanceParams::new(1, 0).unwrap();
        let explicit = block(vec![cmd(2, 4, far, DistSymbol::Explicit)], 2);
        let short = block(vec![cmd(2, 4, far, DistSymbol::Cache(0))], 2);
        let small = block(vec![cmd(2, 4, 5, DistSymbol::Explicit)], 2);
        let tail = block(vec![cmd(2, 0, far, DistSymbol::Explicit)], 2);
        let default = DistanceParams::default();
        assert!(!encodes_all(default, &[&small, &explicit]));
        assert!(encodes_all(wide, &[&small, &explicit]));
        assert!(!encodes_all(near, &[&explicit]));
        // Short codes and insert-only commands code no explicit distance.
        assert!(encodes_all(default, &[&short, &tail]));
        // The first of `a`'s, `b`'s, and the default parameters that fit.
        let with = |mut mb: CompressedMetaBlock, p| {
            mb.distance_params = p;
            mb
        };
        let a = with(small.clone(), near);
        assert_eq!(unified_params(&a, &small), Some(near));
        assert_eq!(
            unified_params(&small, &with(explicit.clone(), wide)),
            Some(wide)
        );
        assert_eq!(unified_params(&a, &explicit), None);
    }

    #[test]
    fn head_len_counts_a_final_insert_only_command_once() {
        let env = MetaBlockEnv {
            data: &[],
            start: 0,
            window_bits: 16,
        };
        let mb = block(
            vec![
                cmd(2, 4, 2, DistSymbol::Explicit),
                cmd(3, 0, 0, DistSymbol::Cache(0)),
            ],
            5,
        );
        assert_eq!(head_len(&mb, 1, &env), Some(6));
        // 2 + 4 + 3 bytes: the insert of the last command is counted once.
        assert_eq!(head_len(&mb, 2, &env), Some(9));
        // A last command that produces nothing is refused.
        let empty_tail = block(
            vec![
                cmd(2, 4, 2, DistSymbol::Explicit),
                cmd(0, 0, 0, DistSymbol::Cache(0)),
            ],
            2,
        );
        assert_eq!(head_len(&empty_tail, 2, &env), None);
        assert_eq!(head_len(&mb, 3, &env), None);
    }

    #[test]
    fn head_len_refuses_a_dictionary_word_transformed_to_nothing() {
        let env = MetaBlockEnv {
            data: &[],
            start: 0,
            window_bits: 16,
        };
        // A transform that leaves nothing of a 4-byte word (it omits more).
        let id = (0..121u32)
            .find(|&id| transform::transformed_len(4, id) == Some(0))
            .unwrap();
        let offset = id << dictionary::size_bits(4).unwrap();
        // After 3 literals the largest backward distance is 3.
        let word = cmd(3, 4, 3 + 1 + offset, DistSymbol::Explicit);
        let mb = block(vec![word, cmd(1, 0, 0, DistSymbol::Cache(0))], 4);
        assert_eq!(head_len(&mb, 1, &env), None);
        assert_eq!(head_len(&mb, 2, &env), Some(4));
    }
}
