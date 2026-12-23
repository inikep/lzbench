// SPDX-License-Identifier: MIT
//! Tests of the parse replay: every way a parse can fail to reproduce the
//! data is rejected.

use super::*;
use krapfli::ir::{BlockSplit, ContextMode, DistanceParams};

fn block(commands: &[(u32, u32, u32, DistSymbol)], literals: &[u8]) -> CompressedMetaBlock {
    let commands: Vec<Command> = commands
        .iter()
        .map(|&(insert_len, copy_len, distance, dist_symbol)| Command {
            insert_len,
            copy_len,
            distance,
            dist_symbol,
        })
        .collect();
    let count = u32::try_from(commands.len()).unwrap_or(0);
    CompressedMetaBlock {
        commands,
        literals: literals.to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit::single(u32::try_from(literals.len()).unwrap_or(0)),
        command_split: BlockSplit::single(count),
        distance_split: BlockSplit::single(count),
        context_modes: Vec::from([ContextMode::Lsb6]),
        literal_context_map: Vec::from([0; 64]),
        distance_context_map: Vec::from([0; 4]),
        codes: None,
    }
}

fn check(data: &[u8], mb: &CompressedMetaBlock) -> Result<[u32; 4], Error> {
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    replay(mb, &env, data.len(), [4, 11, 15, 16])
}

const NONE: DistSymbol = DistSymbol::Implicit;
const EXPLICIT: DistSymbol = DistSymbol::Explicit;

#[test]
fn replays_a_valid_parse() {
    let mb = block(&[(2, 4, 2, EXPLICIT), (1, 0, 0, NONE)], b"abc");
    assert_eq!(check(b"abababc", &mb), Ok([2, 4, 11, 15]));
}

#[test]
fn insert_only_commands_end_the_block_and_insert_something() {
    let early = block(&[(2, 0, 0, NONE), (1, 0, 0, NONE)], b"abc");
    assert_eq!(check(b"abc", &early), Err(BAD));
    let empty = block(&[(3, 0, 0, NONE), (0, 0, 0, NONE)], b"abc");
    assert_eq!(check(b"abc", &empty), Err(BAD));
}

#[test]
fn every_literal_is_used() {
    let extra = block(&[(3, 0, 0, NONE)], b"abcd");
    assert_eq!(check(b"abc", &extra), Err(BAD));
}

#[test]
fn a_short_code_must_resolve_to_the_distance() {
    // The bytes match at distance 1 (and 2), but code 0 means distance 4.
    let wrong = block(&[(2, 4, 1, DistSymbol::Cache(0))], b"aa");
    assert_eq!(check(b"aaaaaa", &wrong), Err(BAD));
    let right = block(&[(4, 2, 4, DistSymbol::Cache(0))], b"abcd");
    assert_eq!(check(b"abcdab", &right), Ok([4, 11, 15, 16]));
}

#[test]
fn copies_must_repeat_the_bytes() {
    let wrong = block(&[(2, 2, 1, EXPLICIT)], b"ab");
    assert_eq!(check(b"abcd", &wrong), Err(BAD));
}
