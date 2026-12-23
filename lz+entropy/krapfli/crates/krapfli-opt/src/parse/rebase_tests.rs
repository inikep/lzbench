// SPDX-License-Identifier: MIT
//! Tests of the distance code repair helpers.

use super::*;

fn cmd(copy_len: u32, dist_symbol: DistSymbol) -> Command {
    Command {
        insert_len: 1,
        copy_len,
        distance: 4,
        dist_symbol,
    }
}

#[test]
fn only_copies_with_a_distance_symbol_read_one() {
    assert!(!reads_distance(&cmd(0, DistSymbol::Implicit)));
    assert!(!reads_distance(&cmd(0, DistSymbol::Explicit)));
    assert!(!reads_distance(&cmd(4, DistSymbol::Implicit)));
    assert!(reads_distance(&cmd(4, DistSymbol::Cache(0))));
    assert!(reads_distance(&cmd(4, DistSymbol::Explicit)));
}

fn inserted(lengths: &[u32], at: u64) -> Vec<u32> {
    let mut split = BlockSplit {
        num_types: 2,
        types: lengths.iter().map(|_| 0).collect(),
        lengths: lengths.to_vec(),
    };
    insert_symbol(&mut split, at);
    split.lengths
}

#[test]
fn inserted_symbol_joins_the_block_of_the_symbol_before_it() {
    let lengths = [2, 3, 4];
    // The first symbol joins the first block.
    assert_eq!(inserted(&lengths, 0), [3, 3, 4]);
    // After the last symbol of a block: that block.
    assert_eq!(inserted(&lengths, 2), [3, 3, 4]);
    assert_eq!(inserted(&lengths, 5), [2, 4, 4]);
    // Inside a block.
    assert_eq!(inserted(&lengths, 3), [2, 4, 4]);
    assert_eq!(inserted(&lengths, 6), [2, 3, 5]);
    // At the end, or past it: the last block.
    assert_eq!(inserted(&lengths, 9), [2, 3, 5]);
    assert_eq!(inserted(&lengths, 20), [2, 3, 5]);
    // An empty split gets one block of the new symbol.
    let mut empty = BlockSplit::default();
    insert_symbol(&mut empty, 0);
    assert_eq!(
        (empty.types, empty.lengths),
        (Vec::from([0]), Vec::from([1]))
    );
}

fn copy_block(dist_symbol: DistSymbol) -> CompressedMetaBlock {
    let commands = Vec::from([
        Command {
            insert_len: 11,
            copy_len: 4,
            distance: 11,
            dist_symbol,
        },
        Command {
            insert_len: 1,
            copy_len: 0,
            distance: 0,
            dist_symbol: DistSymbol::Implicit,
        },
    ]);
    CompressedMetaBlock {
        commands,
        literals: b"abcdefghijkz".to_vec(),
        distance_params: krapfli::ir::DistanceParams::default(),
        literal_split: BlockSplit::single(12),
        command_split: BlockSplit::single(2),
        distance_split: BlockSplit::single(1),
        context_modes: Vec::from([krapfli::ir::ContextMode::Lsb6]),
        literal_context_map: Vec::from([0; 64]),
        distance_context_map: Vec::from([0; 4]),
        codes: None,
    }
}

#[test]
fn a_cache_code_is_kept_only_while_it_resolves_to_its_distance() {
    let data = b"abcdefghijkabcdz";
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    // Code 1 is the second to last distance: 11 from the default cache.
    let default = [4, 11, 15, 16];
    let mut mb = copy_block(DistSymbol::Cache(1));
    assert_eq!(rebase_start_cache(&mut mb, &env, default), Ok(false));
    assert_eq!(mb, copy_block(DistSymbol::Cache(1)));
    // With 11 last, code 1 means 4: the copy is coded again (explicitly).
    let swapped = [11, 4, 15, 16];
    assert_eq!(rebase_start_cache(&mut mb, &env, swapped), Ok(true));
    assert_eq!(mb.commands[0].dist_symbol, DistSymbol::Explicit);
    assert!(crate::parse::end_cache(&mb, &env, swapped).is_ok());
}

#[test]
fn a_copy_that_cannot_be_coded_explicitly_is_an_error() {
    let data = b"abcdefghijkabcdz";
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    // Distance 0 is never in the cache and has no explicit code.
    let mut mb = copy_block(DistSymbol::Cache(1));
    mb.commands[0].distance = 0;
    assert_eq!(
        rebase_start_cache(&mut mb, &env, [4, 11, 15, 16]),
        Err(Error::InvariantViolated("distance cannot be coded"))
    );
}
