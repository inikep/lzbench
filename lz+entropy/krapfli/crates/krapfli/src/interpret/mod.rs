// SPDX-License-Identifier: MIT
//! The IR interpreter: executes a [`Stream`] and validates every invariant.
//!
//! A stream accepted here serializes to a valid RFC 7932 stream that decodes
//! to the same bytes. Prefix codes stored in the IR are not consulted; the
//! serializer validates them separately and falls back to building its own.

pub(crate) mod validate;

use crate::distance::DistanceCache;
use crate::error::{Budget, Error, Limits};
use crate::exec::{ExecState, Output, max_backward_distance};
use crate::ir::{CompressedMetaBlock, DistSymbol, MetaBlock, Stream};
use crate::tables::MAX_META_BLOCK_LEN;

/// What executing one meta-block did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaBlockTrace {
    /// Output offset where the meta-block starts.
    pub start: usize,
    /// Output offset just past the meta-block.
    pub end: usize,
    /// Distance cache before the meta-block.
    pub cache_before: DistanceCache,
    /// Distance cache after the meta-block.
    pub cache_after: DistanceCache,
}

/// Executes the stream and returns the decoded bytes.
///
/// # Errors
/// [`Error::InvalidIr`] or a format error if any invariant is violated, or a
/// limit error if [`Limits`] are exceeded.
pub fn interpret(stream: &Stream, limits: &Limits) -> Result<Vec<u8>, Error> {
    execute(stream, limits).map(|(out, _)| out)
}

/// Executes the stream; returns the output and a trace per meta-block.
///
/// # Errors
/// As [`interpret`].
pub fn execute(stream: &Stream, limits: &Limits) -> Result<(Vec<u8>, Vec<MetaBlockTrace>), Error> {
    let max_backward = max_backward_distance(stream.window_bits)?;
    let mut budget = Budget::new(limits.max_memory_bytes);
    let mut output = Output::new(limits.max_output_bytes);
    let mut cache = DistanceCache::default();
    let mut traces = Vec::new();
    budget.reserve(&mut traces, stream.meta_blocks.len())?;
    for block in &stream.meta_blocks {
        let start = output.len();
        let cache_before = cache;
        let mut exec = ExecState {
            budget: &mut budget,
            output: &mut output,
            cache: &mut cache,
            max_backward,
        };
        match block {
            MetaBlock::Uncompressed(bytes) => {
                check_len(bytes.len())?;
                exec.output.extend(bytes, exec.budget)?;
            }
            MetaBlock::Compressed(mb) => execute_compressed(&mut exec, mb)?,
        }
        let end = output.len();
        check_len(end.saturating_sub(start))?;
        traces.push(MetaBlockTrace {
            start,
            end,
            cache_before,
            cache_after: cache,
        });
    }
    Ok((output.into_bytes(), traces))
}

/// The error for a meta-block that produces more than 2^24 bytes.
const TOO_LONG: Error = Error::InvalidIr("meta-block longer than 2^24 bytes");

fn check_len(len: usize) -> Result<(), Error> {
    let max = usize::try_from(MAX_META_BLOCK_LEN).unwrap_or(usize::MAX);
    if len > max {
        return Err(TOO_LONG);
    }
    Ok(())
}

/// Validates and executes one compressed meta-block.
fn execute_compressed(exec: &mut ExecState<'_>, mb: &CompressedMetaBlock) -> Result<(), Error> {
    validate::validate_structure(mb)?;
    let mut lit_pos = 0usize;
    // Output bytes this meta-block may still produce; checked before every
    // write so an oversized meta-block fails before it allocates.
    let mut room = MAX_META_BLOCK_LEN;
    let count = mb.commands.len();
    for (i, cmd) in mb.commands.iter().enumerate() {
        let insert = usize::try_from(cmd.insert_len).map_err(|_| Error::Overflow)?;
        let end = lit_pos.checked_add(insert).ok_or(Error::Overflow)?;
        let lits = mb.literals.get(lit_pos..end).ok_or(Error::InvalidIr(
            "literal count differs from insert lengths",
        ))?;
        room = room.checked_sub(cmd.insert_len).ok_or(TOO_LONG)?;
        exec.output.extend(lits, exec.budget)?;
        lit_pos = end;
        if cmd.copy_len == 0 {
            continue;
        }
        let expected = match cmd.dist_symbol {
            DistSymbol::Implicit => exec.cache.resolve(0),
            DistSymbol::Cache(k) => exec.cache.resolve(k),
            DistSymbol::Explicit => Some(cmd.distance),
        };
        if expected != Some(cmd.distance) {
            return Err(Error::InvalidIr("distance does not match its symbol"));
        }
        let produced = exec
            .copy(cmd.copy_len, cmd.distance, cmd.dist_symbol, room)
            .map_err(|e| if e == Error::BlockLength { TOO_LONG } else { e })?;
        room = room.saturating_sub(produced);
        if produced == 0 && i.saturating_add(1) == count {
            return Err(Error::InvalidIr("final command copies nothing"));
        }
    }
    Ok(())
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
    use crate::ir::{BlockSplit, Command};

    fn mb(commands: Vec<Command>, literals: &[u8]) -> MetaBlock {
        let explicit = commands
            .iter()
            .filter(|c| c.copy_len != 0 && c.dist_symbol != DistSymbol::Implicit)
            .count() as u32;
        MetaBlock::Compressed(Box::new(CompressedMetaBlock {
            literal_split: BlockSplit::single(literals.len() as u32),
            command_split: BlockSplit::single(commands.len() as u32),
            distance_split: BlockSplit::single(explicit),
            commands,
            literals: literals.to_vec(),
            distance_params: DistanceParams::default(),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        }))
    }

    fn cmd(insert_len: u32, copy_len: u32, distance: u32, dist_symbol: DistSymbol) -> Command {
        Command {
            insert_len,
            copy_len,
            distance,
            dist_symbol,
        }
    }

    fn run(blocks: Vec<MetaBlock>) -> Result<Vec<u8>, Error> {
        interpret(
            &Stream {
                window_bits: 16,
                meta_blocks: blocks,
            },
            &Limits::default(),
        )
    }

    #[test]
    fn copies_and_cache() {
        let out = run(vec![mb(
            vec![
                cmd(2, 4, 2, DistSymbol::Explicit),
                cmd(1, 3, 2, DistSymbol::Implicit),
                cmd(0, 2, 2, DistSymbol::Cache(0)),
                cmd(1, 0, 0, DistSymbol::Implicit),
            ],
            b"abcz",
        )])
        .unwrap();
        assert_eq!(out, b"abababcbcbcbz");
    }

    #[test]
    fn dictionary_and_uncompressed() {
        let out = run(vec![
            MetaBlock::Uncompressed(b"xy".to_vec()),
            mb(vec![cmd(0, 4, 3, DistSymbol::Explicit)], b""),
        ])
        .unwrap();
        assert_eq!(out, b"xytime");
    }

    #[test]
    fn rejects_bad_ir() {
        // Cache code 1 at the start resolves to 11, not 5.
        assert!(run(vec![mb(vec![cmd(1, 4, 5, DistSymbol::Cache(1))], b"a")]).is_err());
        // Insert-only command that is not last.
        assert!(
            run(vec![mb(
                vec![
                    cmd(1, 0, 0, DistSymbol::Implicit),
                    cmd(1, 0, 0, DistSymbol::Implicit)
                ],
                b"ab"
            )])
            .is_err()
        );
        // Literal count mismatch.
        assert!(run(vec![mb(vec![cmd(2, 0, 0, DistSymbol::Implicit)], b"a")]).is_err());
        // Dictionary word length out of range.
        assert!(run(vec![mb(vec![cmd(0, 3, 1, DistSymbol::Explicit)], b"")]).is_err());
        // Window bits out of range.
        let s = Stream {
            window_bits: 25,
            meta_blocks: vec![],
        };
        assert_eq!(
            interpret(&s, &Limits::default()),
            Err(Error::InvalidWindowBits)
        );
        // Output limit.
        let s = Stream {
            window_bits: 16,
            meta_blocks: vec![MetaBlock::Uncompressed(vec![0; 10])],
        };
        let limits = Limits {
            max_output_bytes: 5,
            max_memory_bytes: usize::MAX,
        };
        assert_eq!(interpret(&s, &limits), Err(Error::OutputLimit));
        // Uncompressed block above 2^24 bytes.
        let s = Stream {
            window_bits: 16,
            meta_blocks: vec![MetaBlock::Uncompressed(vec![0; (1 << 24) + 1])],
        };
        assert!(interpret(&s, &Limits::default()).is_err());
    }

    #[test]
    fn trace_records_cache() {
        let s = Stream {
            window_bits: 16,
            meta_blocks: vec![mb(vec![cmd(3, 2, 1, DistSymbol::Explicit)], b"abc")],
        };
        let (out, trace) = execute(&s, &Limits::default()).unwrap();
        assert_eq!(out, b"abccc");
        assert_eq!(trace[0].cache_after.0, [1, 4, 11, 15]);
        assert_eq!((trace[0].start, trace[0].end), (0, 5));
    }

    #[test]
    fn a_final_copy_that_produces_nothing_is_rejected() {
        // Dictionary reference whose transform omits the whole 4-byte word.
        let id = (0..121u32)
            .find(|&id| crate::transform::transformed_len(4, id) == Some(0))
            .unwrap();
        let empty = cmd(0, 4, 1 + id * 1024, DistSymbol::Explicit);
        assert_eq!(
            run(vec![mb(vec![empty], b"")]),
            Err(Error::InvalidIr("final command copies nothing"))
        );
        // The same copy before another command is fine and adds no bytes.
        let out = run(vec![mb(
            vec![empty, cmd(1, 0, 0, DistSymbol::Implicit)],
            b"z",
        )])
        .unwrap();
        assert_eq!(out, b"z");
    }
}
