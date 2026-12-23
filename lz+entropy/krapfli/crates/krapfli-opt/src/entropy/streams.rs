// SPDX-License-Identifier: MIT
//! The three symbol streams of a compressed meta-block, extracted once.
//!
//! Commands and literals never change during entropy optimization, so the
//! symbols, literal context ids under every context mode, and distance
//! contexts are computed up front.

use super::invalid;
use crate::types::Error;
use krapfli::MetaBlockEnv;
use krapfli::context::literal_context;
use krapfli::ir::{Command, CompressedMetaBlock, ContextMode, DistSymbol, DistanceParams};
use krapfli::tables::{COPY_LENGTH, CommandCode, INSERT_LENGTH, find_code, join_command};

/// Marks a position whose symbol is chosen by the serializer (the final
/// insert-only command); it costs nothing under every model.
pub(super) const FREE: u16 = u16::MAX;

/// The four context modes in stream order (index = two-bit stream value).
pub(super) const MODES: [ContextMode; 4] = [
    ContextMode::Lsb6,
    ContextMode::Msb6,
    ContextMode::Utf8,
    ContextMode::Signed,
];

/// Index of `mode` in [`MODES`].
pub(super) fn mode_index(mode: ContextMode) -> usize {
    match mode {
        ContextMode::Lsb6 => 0,
        ContextMode::Msb6 => 1,
        ContextMode::Utf8 => 2,
        ContextMode::Signed => 3,
    }
}

/// How an explicitly coded distance is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DistValue {
    /// Short code 0..=15.
    Cache(u8),
    /// An explicit distance, coded with the distance parameters.
    Explicit(u32),
}

/// Symbol streams of one meta-block.
#[derive(Debug, Clone)]
pub(super) struct Streams {
    /// Literal bytes as symbols.
    pub(super) literals: Vec<u16>,
    /// Literal context id under each mode of [`MODES`].
    pub(super) literal_ctx: [Vec<u8>; 4],
    /// Command symbols ([`FREE`] for a final insert-only command).
    pub(super) commands: Vec<u16>,
    /// Distance context (0..=3) of every explicitly coded distance.
    pub(super) distance_ctx: Vec<u8>,
    /// Every explicitly coded distance.
    pub(super) distances: Vec<DistValue>,
}

/// Output position tracking while walking the commands.
struct Walker<'a> {
    data: &'a [u8],
    pos: usize,
    max_backward: u32,
}

impl Walker<'_> {
    fn byte_before(&self, back: usize) -> u8 {
        self.pos
            .checked_sub(back)
            .and_then(|i| self.data.get(i))
            .copied()
            .unwrap_or(0)
    }

    /// Bytes produced by the copy of `cmd` at the current position.
    fn produced(&self, cmd: &Command) -> Result<usize, Error> {
        let pos32 = u32::try_from(self.pos).unwrap_or(u32::MAX);
        let max_distance = pos32.min(self.max_backward);
        let copy = usize::try_from(cmd.copy_len).map_err(|_| invalid("copy length"))?;
        if cmd.distance <= max_distance {
            return Ok(copy);
        }
        let bits = krapfli::dictionary::size_bits(cmd.copy_len)
            .ok_or(invalid("dictionary word length"))?;
        let id = cmd
            .distance
            .checked_sub(max_distance)
            .and_then(|x| x.checked_sub(1))
            .map(|x| x.wrapping_shr(bits))
            .ok_or(invalid("dictionary distance"))?;
        krapfli::transform::transformed_len(copy, id).ok_or(invalid("transform"))
    }
}

/// Command symbol of a command with a copy.
fn command_symbol(cmd: &Command) -> Result<u16, Error> {
    let ins = find_code(&INSERT_LENGTH, cmd.insert_len).ok_or(invalid("insert"))?;
    let copy = find_code(&COPY_LENGTH, cmd.copy_len).ok_or(invalid("copy"))?;
    let code = CommandCode {
        insert_code: u32::try_from(ins).map_err(|_| invalid("insert"))?,
        copy_code: u32::try_from(copy).map_err(|_| invalid("copy"))?,
        implicit_distance: cmd.dist_symbol == DistSymbol::Implicit,
    };
    let sym = join_command(code).ok_or(invalid("command symbol"))?;
    u16::try_from(sym).map_err(|_| invalid("command symbol"))
}

fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), Error> {
    v.try_reserve(n).map_err(|_| Error::AllocationFailed)
}

impl Streams {
    /// Extracts the streams of `mb`.
    ///
    /// # Errors
    /// [`Error::InvalidIr`] if a command cannot be coded, or
    /// [`Error::AllocationFailed`].
    pub(super) fn extract(mb: &CompressedMetaBlock, env: &MetaBlockEnv<'_>) -> Result<Self, Error> {
        let mut s = Self::with_capacity(mb)?;
        let max_backward = 1u32
            .checked_shl(u32::from(env.window_bits))
            .and_then(|w| w.checked_sub(16))
            .ok_or(invalid("window bits"))?;
        let mut w = Walker {
            data: env.data,
            pos: env.start,
            max_backward,
        };
        let mut lit = mb.literals.iter();
        for cmd in &mb.commands {
            for _ in 0..cmd.insert_len {
                let byte = *lit.next().ok_or(invalid("literal count"))?;
                s.push_literal(byte, w.byte_before(1), w.byte_before(2));
                w.pos = w.pos.saturating_add(1);
            }
            if cmd.copy_len == 0 {
                s.commands.push(FREE);
                continue;
            }
            s.commands.push(command_symbol(cmd)?);
            s.push_distance(cmd);
            w.pos = w.pos.saturating_add(w.produced(cmd)?);
        }
        Ok(s)
    }

    fn with_capacity(mb: &CompressedMetaBlock) -> Result<Self, Error> {
        let n = mb.literals.len();
        let mut s = Self {
            literals: Vec::new(),
            literal_ctx: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            commands: Vec::new(),
            distance_ctx: Vec::new(),
            distances: Vec::new(),
        };
        reserve(&mut s.literals, n)?;
        for v in &mut s.literal_ctx {
            reserve(v, n)?;
        }
        reserve(&mut s.commands, mb.commands.len())?;
        reserve(&mut s.distance_ctx, mb.commands.len())?;
        reserve(&mut s.distances, mb.commands.len())?;
        Ok(s)
    }

    fn push_literal(&mut self, byte: u8, p1: u8, p2: u8) {
        self.literals.push(u16::from(byte));
        for (v, mode) in self.literal_ctx.iter_mut().zip(MODES) {
            v.push(literal_context(mode, p1, p2));
        }
    }

    fn push_distance(&mut self, cmd: &Command) {
        let value = match cmd.dist_symbol {
            DistSymbol::Implicit => return,
            DistSymbol::Cache(k) => DistValue::Cache(k),
            DistSymbol::Explicit => DistValue::Explicit(cmd.distance),
        };
        let ctx = krapfli::tables::distance_context(cmd.copy_len);
        self.distance_ctx.push(u8::try_from(ctx).unwrap_or(3));
        self.distances.push(value);
    }

    /// Distance symbols under `params` and the total number of extra bits,
    /// or `None` if some distance cannot be coded with `params`.
    pub(super) fn distance_symbols(&self, params: DistanceParams) -> Option<(Vec<u16>, u64)> {
        let mut out = Vec::new();
        out.try_reserve(self.distances.len()).ok()?;
        let mut extra = 0u64;
        for d in &self.distances {
            match *d {
                DistValue::Cache(k) => out.push(u16::from(k)),
                DistValue::Explicit(dist) => {
                    let (sym, bits, _) = params.encode(dist)?;
                    out.push(u16::try_from(sym).ok()?);
                    extra = extra.saturating_add(u64::from(bits));
                }
            }
        }
        Some((out, extra))
    }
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

    #[test]
    fn extracts_contexts_and_distances() {
        let data = b"abcabcabcX";
        let mb = CompressedMetaBlock {
            commands: vec![
                Command {
                    insert_len: 3,
                    copy_len: 6,
                    distance: 3,
                    dist_symbol: DistSymbol::Explicit,
                },
                Command {
                    insert_len: 1,
                    copy_len: 0,
                    distance: 0,
                    dist_symbol: DistSymbol::Implicit,
                },
            ],
            literals: b"abcX".to_vec(),
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(4),
            command_split: BlockSplit::single(2),
            distance_split: BlockSplit::single(1),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        };
        let env = MetaBlockEnv {
            data,
            start: 0,
            window_bits: 16,
        };
        let s = Streams::extract(&mb, &env).unwrap();
        assert_eq!(s.literals, vec![97, 98, 99, 88]);
        // Lsb6 context of the last literal is the low six bits of the preceding 'c'.
        assert_eq!(
            s.literal_ctx[0],
            vec![0, b'a' & 0x3F, b'b' & 0x3F, b'c' & 0x3F]
        );
        assert_eq!(s.commands.len(), 2);
        assert_eq!(s.commands[1], FREE);
        assert_eq!(s.distances, vec![DistValue::Explicit(3)]);
        assert_eq!(s.distance_ctx, vec![3]);
        let (sym, extra) = s.distance_symbols(DistanceParams::default()).unwrap();
        assert_eq!((sym.len(), extra > 0 || sym[0] >= 16), (1, true));
    }
}
