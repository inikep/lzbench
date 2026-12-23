// SPDX-License-Identifier: MIT
//! Structural validation of compressed meta-blocks (everything that does not
//! depend on the decoded data or the distance cache).

use crate::error::Error;
use crate::ir::{BlockSplit, Command, CompressedMetaBlock, DistSymbol};
use crate::parse::header::UNBOUNDED_BLOCK;
use crate::tables::BLOCK_LENGTH;
use krapfli_verified::tables as verified;

/// Insert and copy length codes of a command (copy code 0 for insert-only).
///
/// The codes come from the `krapfli_verified::tables` encoders.
pub(crate) fn length_codes(cmd: &Command) -> Result<(u32, u32), Error> {
    if let Some(codes) = small_length_codes(cmd) {
        return Ok(codes);
    }
    let (ins, _, _) = verified::insert_length_encode(cmd.insert_len);
    if ins == verified::CODE_INVALID {
        return Err(Error::InvalidIr("insert length"));
    }
    let copy = if cmd.copy_len == 0 {
        0
    } else {
        let (copy, _, _) = verified::copy_length_encode(cmd.copy_len);
        if copy == verified::CODE_INVALID {
            return Err(Error::InvalidIr("copy length"));
        }
        copy
    };
    Ok((ins, copy))
}

/// Lengths below this have their codes in [`code_table`].
const TABLE_LEN: usize = 1024;

/// Insert codes and copy codes of every length below [`TABLE_LEN`], each
/// computed once by the same verified encoders (`u8::MAX` where a length has
/// no code). The serializer looks up the codes of every command many times.
fn code_table() -> &'static [[u8; TABLE_LEN]; 2] {
    static TABLE: std::sync::OnceLock<[[u8; TABLE_LEN]; 2]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let code = |c: u32| u8::try_from(c).unwrap_or(u8::MAX);
        let len = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        [
            core::array::from_fn(|v| code(verified::insert_length_encode(len(v)).0)),
            core::array::from_fn(|v| code(verified::copy_length_encode(len(v)).0)),
        ]
    })
}

/// [`length_codes`] from [`code_table`], or `None` when a length is not in
/// the table or has no code.
fn small_length_codes(cmd: &Command) -> Option<(u32, u32)> {
    let [insert, copy] = code_table();
    let ins = *insert.get(usize::try_from(cmd.insert_len).ok()?)?;
    let copy = if cmd.copy_len == 0 {
        0
    } else {
        *copy.get(usize::try_from(cmd.copy_len).ok()?)?
    };
    (ins != u8::MAX && copy != u8::MAX).then_some((u32::from(ins), u32::from(copy)))
}

/// True when the command reads a distance symbol from the stream.
#[must_use]
pub(crate) fn has_explicit_distance(cmd: &Command) -> bool {
    cmd.copy_len != 0 && cmd.dist_symbol != DistSymbol::Implicit
}

/// Checks a block split against the number of symbols it must cover.
pub(crate) fn check_split(split: &BlockSplit, total: u64) -> Result<(), Error> {
    if split.num_types == 0 || split.num_types > 256 {
        return Err(Error::InvalidIr("number of block types"));
    }
    if split.types.len() != split.lengths.len() {
        return Err(Error::InvalidIr("block split vectors differ in length"));
    }
    if split.num_types == 1 && split.types.len() > 1 {
        return Err(Error::InvalidIr("block switch with one block type"));
    }
    if split.types.first().is_some_and(|&t| t != 0) {
        return Err(Error::InvalidIr("first block type must be 0"));
    }
    if split.types.iter().any(|&t| u16::from(t) >= split.num_types) {
        return Err(Error::InvalidIr("block type out of range"));
    }
    if split.lengths.contains(&0) {
        return Err(Error::InvalidIr("empty block"));
    }
    if split.total() != total {
        return Err(Error::InvalidIr("block split does not cover the symbols"));
    }
    // A decoder counts the symbols of a single-type category down from
    // 2^24 and fails on a block switch after that; with two or more types,
    // every block count must be representable by a block count code.
    let max_block = if split.num_types == 1 {
        u64::from(UNBOUNDED_BLOCK)
    } else {
        BLOCK_LENGTH.last().map_or(0, |r| u64::from(r.max()))
    };
    if split.lengths.iter().any(|&l| u64::from(l) > max_block) {
        return Err(Error::InvalidIr("block longer than a decoder allows"));
    }
    Ok(())
}

/// Checks one command's lengths and distance symbol (position-independent parts).
fn check_command(mb: &CompressedMetaBlock, cmd: &Command, is_last: bool) -> Result<(), Error> {
    let (ins_code, copy_code) = length_codes(cmd)?;
    if cmd.copy_len == 0 {
        if !is_last || cmd.insert_len == 0 {
            return Err(Error::InvalidIr(
                "insert-only command must be last and non-empty",
            ));
        }
        return Ok(());
    }
    match cmd.dist_symbol {
        DistSymbol::Implicit => {
            if ins_code >= 8 || copy_code >= 16 {
                return Err(Error::InvalidIr("implicit distance needs a short command"));
            }
        }
        DistSymbol::Cache(k) => {
            if k >= 16 {
                return Err(Error::InvalidIr("short distance code out of range"));
            }
        }
        DistSymbol::Explicit => {
            if mb.distance_params.encode(cmd.distance).is_none() {
                return Err(Error::InvalidIr("distance not encodable"));
            }
        }
    }
    Ok(())
}

/// Validates every structural invariant of a compressed meta-block.
pub(crate) fn validate_structure(mb: &CompressedMetaBlock) -> Result<(), Error> {
    if !mb.distance_params.is_valid() {
        return Err(Error::InvalidIr("distance parameters"));
    }
    let n = mb.commands.len();
    let mut inserted = 0u64;
    let mut explicit = 0u64;
    for (i, cmd) in mb.commands.iter().enumerate() {
        check_command(mb, cmd, i.saturating_add(1) == n)?;
        inserted = inserted.saturating_add(u64::from(cmd.insert_len));
        explicit = explicit.saturating_add(u64::from(has_explicit_distance(cmd)));
    }
    let literal_count = u64::try_from(mb.literals.len()).map_err(|_| Error::Overflow)?;
    if inserted != literal_count {
        return Err(Error::InvalidIr(
            "literal count differs from insert lengths",
        ));
    }
    let command_count = u64::try_from(n).map_err(|_| Error::Overflow)?;
    check_split(&mb.literal_split, literal_count)?;
    check_split(&mb.command_split, command_count)?;
    check_split(&mb.distance_split, explicit)?;
    let lit_types = usize::from(mb.literal_split.num_types);
    if mb.context_modes.len() != lit_types {
        return Err(Error::InvalidIr("one context mode per literal block type"));
    }
    if mb.literal_context_map.len() != lit_types.saturating_mul(64) {
        return Err(Error::InvalidIr("literal context map size"));
    }
    let dist_types = usize::from(mb.distance_split.num_types);
    if mb.distance_context_map.len() != dist_types.saturating_mul(4) {
        return Err(Error::InvalidIr("distance context map size"));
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

    #[test]
    fn length_code_table_matches_encoders() {
        for insert_len in (0..TABLE_LEN as u32 + 4).chain([22_593, 22_594, u32::MAX]) {
            for copy_len in (0..TABLE_LEN as u32 + 4).chain([2_118, 2_119, u32::MAX]) {
                let cmd = Command {
                    insert_len,
                    copy_len,
                    distance: 1,
                    dist_symbol: DistSymbol::Explicit,
                };
                let (ins, _, _) = verified::insert_length_encode(insert_len);
                let (copy, _, _) = verified::copy_length_encode(copy_len);
                let expected = match (ins, copy_len, copy) {
                    (verified::CODE_INVALID, _, _) => None,
                    (_, 0, _) => Some((ins, 0)),
                    (_, _, verified::CODE_INVALID) => None,
                    _ => Some((ins, copy)),
                };
                assert_eq!(length_codes(&cmd).ok(), expected, "{insert_len} {copy_len}");
            }
        }
    }

    fn split(num_types: u16, types: Vec<u8>, lengths: Vec<u32>) -> BlockSplit {
        BlockSplit {
            num_types,
            types,
            lengths,
        }
    }

    #[test]
    fn split_checks() {
        assert!(check_split(&split(1, vec![0], vec![3]), 3).is_ok());
        assert!(check_split(&split(1, vec![], vec![]), 0).is_ok());
        assert!(check_split(&split(0, vec![], vec![]), 0).is_err());
        assert!(check_split(&split(257, vec![], vec![]), 0).is_err());
        assert!(check_split(&split(2, vec![0], vec![]), 0).is_err());
        assert!(check_split(&split(1, vec![0, 0], vec![1, 1]), 2).is_err());
        assert!(check_split(&split(2, vec![1], vec![1]), 1).is_err());
        assert!(check_split(&split(2, vec![0, 2], vec![1, 1]), 2).is_err());
        assert!(check_split(&split(2, vec![0, 1], vec![1, 0]), 1).is_err());
        assert!(check_split(&split(2, vec![0, 1], vec![1, 1]), 3).is_err());
        assert!(check_split(&split(2, vec![0, 1, 0], vec![1, 1, 5]), 7).is_ok());
    }

    #[test]
    fn codes() {
        let c = |i, c| Command {
            insert_len: i,
            copy_len: c,
            distance: 1,
            dist_symbol: DistSymbol::Explicit,
        };
        assert_eq!(length_codes(&c(0, 2)).unwrap(), (0, 0));
        assert_eq!(length_codes(&c(22594, 2118)).unwrap(), (23, 23));
        assert!(length_codes(&c(0, 1)).is_err());
        assert!(length_codes(&c(u32::MAX, 2)).is_err());
        assert!(has_explicit_distance(&c(1, 2)));
        assert!(!has_explicit_distance(&c(1, 0)));
    }

    fn cmd(insert_len: u32, copy_len: u32, dist_symbol: DistSymbol) -> Command {
        Command {
            insert_len,
            copy_len,
            distance: 1,
            dist_symbol,
        }
    }

    fn block() -> CompressedMetaBlock {
        CompressedMetaBlock {
            commands: vec![cmd(1, 4, DistSymbol::Explicit)],
            literals: vec![b'a'],
            distance_params: DistanceParams::default(),
            literal_split: BlockSplit::single(1),
            command_split: BlockSplit::single(1),
            distance_split: BlockSplit::single(1),
            context_modes: vec![ContextMode::Lsb6],
            literal_context_map: vec![0; 64],
            distance_context_map: vec![0; 4],
            codes: None,
        }
    }

    fn invalid(mb: &CompressedMetaBlock, why: &'static str) {
        assert_eq!(validate_structure(mb), Err(Error::InvalidIr(why)));
    }

    #[test]
    fn split_type_count_and_block_length_limits() {
        // 256 block types is the maximum; 257 is one too many.
        assert!(check_split(&split(256, vec![0], vec![1]), 1).is_ok());
        assert!(check_split(&split(257, vec![0], vec![1]), 1).is_err());
        // A single type counts down from 2^24.
        let unbounded = UNBOUNDED_BLOCK;
        let one = |len| split(1, vec![0], vec![len]);
        assert!(check_split(&one(unbounded), u64::from(unbounded)).is_ok());
        let too_long = unbounded + 1;
        assert_eq!(
            check_split(&one(too_long), u64::from(too_long)),
            Err(Error::InvalidIr("block longer than a decoder allows"))
        );
        // With two types the limit is the largest block count code.
        let max = BLOCK_LENGTH.last().unwrap().max();
        let two = |len| split(2, vec![0, 1], vec![len, 1]);
        assert!(check_split(&two(max), u64::from(max) + 1).is_ok());
        assert_eq!(
            check_split(&two(max + 1), u64::from(max) + 2),
            Err(Error::InvalidIr("block longer than a decoder allows"))
        );
    }

    #[test]
    fn split_error_messages() {
        let msg = |s: BlockSplit, total| check_split(&s, total).unwrap_err();
        assert_eq!(
            msg(split(0, vec![], vec![]), 0),
            Error::InvalidIr("number of block types")
        );
        assert_eq!(
            msg(split(2, vec![0], vec![]), 0),
            Error::InvalidIr("block split vectors differ in length")
        );
        assert_eq!(
            msg(split(1, vec![0, 0], vec![1, 1]), 2),
            Error::InvalidIr("block switch with one block type")
        );
        assert_eq!(
            msg(split(2, vec![1], vec![1]), 1),
            Error::InvalidIr("first block type must be 0")
        );
        assert_eq!(
            msg(split(2, vec![0, 2], vec![1, 1]), 2),
            Error::InvalidIr("block type out of range")
        );
        assert_eq!(
            msg(split(2, vec![0, 1], vec![1, 0]), 1),
            Error::InvalidIr("empty block")
        );
        assert_eq!(
            msg(split(1, vec![0], vec![2]), 3),
            Error::InvalidIr("block split does not cover the symbols")
        );
    }

    #[test]
    fn length_code_errors() {
        let explicit = |i, c| cmd(i, c, DistSymbol::Explicit);
        assert_eq!(
            length_codes(&explicit(u32::MAX, 2)),
            Err(Error::InvalidIr("insert length"))
        );
        assert_eq!(
            length_codes(&explicit(0, 1)),
            Err(Error::InvalidIr("copy length"))
        );
        // An insert-only command skips the copy code lookup entirely.
        assert_eq!(length_codes(&explicit(3, 0)), Ok((3, 0)));
        assert!(has_explicit_distance(&cmd(0, 2, DistSymbol::Cache(0))));
        assert!(!has_explicit_distance(&cmd(0, 2, DistSymbol::Implicit)));
    }

    #[test]
    fn valid_block_passes() {
        assert_eq!(validate_structure(&block()), Ok(()));
        let mut mb = block();
        mb.commands = vec![
            cmd(1, 4, DistSymbol::Explicit),
            cmd(0, 3, DistSymbol::Implicit),
            cmd(0, 3, DistSymbol::Cache(15)),
            cmd(2, 0, DistSymbol::Implicit),
        ];
        mb.literals = vec![1, 2, 3];
        mb.literal_split = BlockSplit::single(3);
        mb.command_split = BlockSplit::single(4);
        mb.distance_split = BlockSplit::single(2);
        assert_eq!(validate_structure(&mb), Ok(()));
    }

    #[test]
    fn insert_only_command_rules() {
        let mut mb = block();
        mb.commands = vec![cmd(1, 0, DistSymbol::Implicit)];
        mb.distance_split = BlockSplit::single(0);
        assert_eq!(validate_structure(&mb), Ok(()));
        // Not last.
        mb.commands = vec![
            cmd(1, 0, DistSymbol::Implicit),
            cmd(0, 2, DistSymbol::Implicit),
        ];
        mb.command_split = BlockSplit::single(2);
        invalid(&mb, "insert-only command must be last and non-empty");
        // Last but empty.
        mb.commands = vec![cmd(0, 0, DistSymbol::Implicit)];
        mb.command_split = BlockSplit::single(1);
        mb.literals = vec![];
        mb.literal_split = BlockSplit::single(0);
        invalid(&mb, "insert-only command must be last and non-empty");
    }

    #[test]
    fn implicit_distance_needs_short_codes() {
        let implicit = |i, c| {
            let mut mb = block();
            mb.commands = vec![cmd(i, c, DistSymbol::Implicit)];
            mb.literals = vec![0; i as usize];
            mb.literal_split = BlockSplit::single(i);
            mb.distance_split = BlockSplit::single(0);
            mb
        };
        // Insert code 7 and copy code 15 are the largest that still fit a short command.
        assert_eq!(length_codes(&cmd(9, 69, DistSymbol::Implicit)), Ok((7, 15)));
        assert_eq!(validate_structure(&implicit(9, 69)), Ok(()));
        let msg = "implicit distance needs a short command";
        // Insert code 8 (10 literals) with a small copy code.
        assert_eq!(length_codes(&cmd(10, 2, DistSymbol::Implicit)), Ok((8, 0)));
        invalid(&implicit(10, 2), msg);
        // Small insert code with copy code 16 (copy length 70).
        assert_eq!(length_codes(&cmd(0, 70, DistSymbol::Implicit)), Ok((0, 16)));
        invalid(&implicit(0, 70), msg);
    }

    #[test]
    fn cache_and_explicit_distance_rules() {
        let mut mb = block();
        mb.commands = vec![cmd(1, 4, DistSymbol::Cache(15))];
        mb.distance_split = BlockSplit::single(1);
        assert_eq!(validate_structure(&mb), Ok(()));
        mb.commands = vec![cmd(1, 4, DistSymbol::Cache(16))];
        invalid(&mb, "short distance code out of range");
        let mut mb = block();
        mb.commands = vec![Command {
            distance: 0,
            ..cmd(1, 4, DistSymbol::Explicit)
        }];
        invalid(&mb, "distance not encodable");
    }

    #[test]
    fn structural_mismatches_are_rejected() {
        let mut mb = block();
        mb.distance_params = DistanceParams {
            npostfix: 4,
            ndirect: 0,
        };
        invalid(&mb, "distance parameters");
        let mut mb = block();
        mb.literals = vec![b'a', b'b'];
        invalid(&mb, "literal count differs from insert lengths");
        let mut mb = block();
        mb.literal_split = BlockSplit::single(2);
        invalid(&mb, "block split does not cover the symbols");
        let mut mb = block();
        mb.command_split = BlockSplit::single(2);
        invalid(&mb, "block split does not cover the symbols");
        let mut mb = block();
        mb.distance_split = BlockSplit::single(2);
        invalid(&mb, "block split does not cover the symbols");
        let mut mb = block();
        mb.context_modes = vec![ContextMode::Lsb6; 2];
        invalid(&mb, "one context mode per literal block type");
        let mut mb = block();
        mb.literal_context_map = vec![0; 63];
        invalid(&mb, "literal context map size");
        let mut mb = block();
        mb.distance_context_map = vec![0; 5];
        invalid(&mb, "distance context map size");
    }
}
