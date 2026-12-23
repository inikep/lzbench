// SPDX-License-Identifier: MIT
//! The intermediate representation (IR) of an RFC 7932 stream.
//!
//! The IR captures every decision that affects the decoded output or the
//! stream structure (commands, literals, block splits, context maps, distance
//! parameters), and optionally the prefix code lengths that were parsed.
//! Bit-level encoding choices that do not change the meaning (how a prefix
//! code or context map is encoded, which block switch symbol is used, whether
//! a meta-block is stored uncompressed) are left to the serializer.

pub use crate::context::ContextMode;
pub use crate::distance::DistanceParams;

/// A complete Brotli stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stream {
    /// Window size exponent, 10..=24 (the window is `2^window_bits - 16` bytes).
    pub window_bits: u8,
    /// Meta-blocks in stream order. Metadata blocks and the empty last
    /// meta-block are not represented; the serializer adds the latter.
    pub meta_blocks: Vec<MetaBlock>,
}

/// A meta-block carrying data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetaBlock {
    /// A compressed meta-block.
    Compressed(Box<CompressedMetaBlock>),
    /// An uncompressed meta-block holding these bytes.
    Uncompressed(Vec<u8>),
}

/// A compressed meta-block.
///
/// Invariants (checked by [`crate::interpret()`]):
/// - `literals.len()` equals the sum of `insert_len` over `commands`;
/// - only the last command may have `copy_len == 0`, and then `insert_len > 0`;
/// - `literal_split` covers `literals.len()` symbols, `command_split` covers
///   `commands.len()`, and `distance_split` covers the commands whose
///   distance symbol is read from the stream (`copy_len > 0` and not
///   [`DistSymbol::Implicit`]);
/// - `context_modes.len() == literal_split.num_types`,
///   `literal_context_map.len() == 64 * literal_split.num_types`, and
///   `distance_context_map.len() == 4 * distance_split.num_types`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedMetaBlock {
    /// Commands in order.
    pub commands: Vec<Command>,
    /// All literal bytes of the meta-block, in order.
    pub literals: Vec<u8>,
    /// Distance code parameters.
    pub distance_params: DistanceParams,
    /// Block split of the literal symbols.
    pub literal_split: BlockSplit,
    /// Block split of the command symbols.
    pub command_split: BlockSplit,
    /// Block split of the explicitly coded distance symbols.
    pub distance_split: BlockSplit,
    /// Context mode of each literal block type.
    pub context_modes: Vec<ContextMode>,
    /// Literal context map: entry `64 * block_type + context` is a literal tree index.
    pub literal_context_map: Vec<u8>,
    /// Distance context map: entry `4 * block_type + context` is a distance tree index.
    pub distance_context_map: Vec<u8>,
    /// Prefix code lengths as parsed. When `None`, or when they cannot code
    /// the symbols that are used, the serializer builds optimal codes.
    pub codes: Option<PrefixCodes>,
}

/// One insert-and-copy command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Command {
    /// Number of literals inserted before the copy.
    pub insert_len: u32,
    /// Copy length; 0 marks the final insert-only command of a meta-block.
    /// For a static dictionary reference this is the dictionary word length.
    pub copy_len: u32,
    /// Distance as decoded from the stream. A distance greater than the
    /// maximum backward distance at that point is a static dictionary reference.
    pub distance: u32,
    /// How the distance is coded.
    pub dist_symbol: DistSymbol,
}

/// How a command's distance is represented in the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistSymbol {
    /// Command symbol below 128: the distance is the last distance and no
    /// distance symbol is read. Also used for the final insert-only command.
    Implicit,
    /// Short distance code 0..=15 relative to the distance cache.
    Cache(u8),
    /// A direct or prefix-coded distance with extra bits.
    Explicit,
}

/// A block split for one symbol category.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BlockSplit {
    /// Number of block types, 1..=256.
    pub num_types: u16,
    /// Block type of each block; the first block has type 0.
    pub types: Vec<u8>,
    /// Number of symbols in each block (each at least 1).
    pub lengths: Vec<u32>,
}

impl BlockSplit {
    /// A split with one block type covering `count` symbols.
    #[must_use]
    pub fn single(count: u32) -> Self {
        if count == 0 {
            Self {
                num_types: 1,
                types: Vec::new(),
                lengths: Vec::new(),
            }
        } else {
            Self {
                num_types: 1,
                types: Vec::from([0]),
                lengths: Vec::from([count]),
            }
        }
    }

    /// Total number of symbols covered.
    #[must_use]
    pub fn total(&self) -> u64 {
        // Cannot saturate: it would take more than 2^32 blocks of 2^32 symbols.
        self.lengths
            .iter()
            .fold(0u64, |total, &l| total.saturating_add(u64::from(l)))
    }
}

/// A prefix code given by its code lengths.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrefixCode {
    /// A code with one symbol, which costs zero bits per occurrence.
    Single(u16),
    /// Code length (0 = unused, else 1..=15) of every symbol of the alphabet.
    /// At least two lengths are non-zero and they satisfy Kraft equality.
    Lengths(Vec<u8>),
}

/// Prefix codes of the block switch commands of one category.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlockSwitchCodes {
    /// Code over `num_types + 2` block type symbols.
    pub types: PrefixCode,
    /// Code over the 26 block count symbols.
    pub counts: PrefixCode,
}

/// All prefix codes of a compressed meta-block.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PrefixCodes {
    /// Literal block switch codes (present when there are 2+ literal block types).
    pub literal_switch: Option<BlockSwitchCodes>,
    /// Command block switch codes.
    pub command_switch: Option<BlockSwitchCodes>,
    /// Distance block switch codes.
    pub distance_switch: Option<BlockSwitchCodes>,
    /// Literal trees, indexed by literal context map values.
    pub literal: Vec<PrefixCode>,
    /// Insert-and-copy trees, one per command block type.
    pub command: Vec<PrefixCode>,
    /// Distance trees, indexed by distance context map values.
    pub distance: Vec<PrefixCode>,
}

impl CompressedMetaBlock {
    /// Number of output bytes produced by the commands, given the output
    /// length of dictionary references is not known here: copies count as
    /// `copy_len`. Exact only when there are no dictionary references.
    #[must_use]
    pub fn nominal_len(&self) -> u64 {
        self.commands
            .iter()
            .map(|c| u64::from(c.insert_len).saturating_add(u64::from(c.copy_len)))
            .fold(0u64, u64::saturating_add)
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
    fn split_helpers() {
        assert_eq!(BlockSplit::single(0).total(), 0);
        assert_eq!(BlockSplit::single(0).types.len(), 0);
        let s = BlockSplit::single(7);
        assert_eq!((s.num_types, s.total()), (1, 7));
    }

    #[test]
    fn nominal_len() {
        let mb = CompressedMetaBlock {
            commands: vec![
                Command {
                    insert_len: 3,
                    copy_len: 4,
                    distance: 1,
                    dist_symbol: DistSymbol::Explicit,
                },
                Command {
                    insert_len: 2,
                    copy_len: 0,
                    distance: 0,
                    dist_symbol: DistSymbol::Implicit,
                },
            ],
            literals: vec![0; 5],
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(5),
            command_split: BlockSplit::single(2),
            distance_split: BlockSplit::single(1),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        };
        assert_eq!(mb.nominal_len(), 9);
    }
}
