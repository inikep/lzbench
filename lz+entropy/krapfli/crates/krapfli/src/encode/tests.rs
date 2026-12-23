// SPDX-License-Identifier: MIT
//! Serializer tests: plan consistency checks and exact costs at every effort.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]

use super::*;
use crate::bit_writer::BitCounter;
use crate::context::ContextMode;
use crate::distance::DistanceParams;
use crate::encode::choose::{SMALL_INPUT, SMALL_INPUT_WORK_FACTOR, WORK_CODE_CAP, WORK_PER_BIT};
use crate::encode::code_table::CodeTable;
use crate::encode::plan::Kept;
use crate::encode::plan::{Plan, Planner};
use crate::encode::symbols::TypeOrder;
use crate::encode::write::write_compressed;
use crate::ir::{BlockSplit, BlockSwitchCodes, Command, DistSymbol, PrefixCode, PrefixCodes};
use crate::prefix::work::Work;

/// One insert-only command over two literal block types and two trees.
fn two_tree_block(data: &[u8]) -> CompressedMetaBlock {
    let n = data.len() as u32;
    let mut map = vec![0u8; 64];
    map.extend(core::iter::repeat_n(1u8, 64));
    CompressedMetaBlock {
        commands: vec![Command {
            insert_len: n,
            copy_len: 0,
            distance: 0,
            dist_symbol: DistSymbol::Implicit,
        }],
        literals: data.to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit {
            num_types: 2,
            types: vec![0, 1, 0],
            lengths: vec![7, n - 17, 10],
        },
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(0),
        context_modes: vec![ContextMode::Lsb6, ContextMode::Utf8],
        literal_context_map: map,
        distance_context_map: vec![0; 4],
        codes: None,
    }
}

fn sample() -> Vec<u8> {
    (0..300u32)
        .map(|i| b"abcdefghij0123"[(i * 7 % 14) as usize])
        .collect()
}

#[test]
fn inconsistent_plans_are_errors() {
    let data = sample();
    let mb = two_tree_block(&data);
    let env = MetaBlockEnv {
        data: &data,
        start: 0,
        window_bits: 16,
    };
    let mut planner = Planner::new(&mb, env, Work::unlimited());
    let plan = planner.built(CodeEffort::Fast, TypeOrder::Next).unwrap();
    assert!(planner.cost(&plan).is_ok());
    let write = |p: &Plan| write_compressed(&mut BitCounter::new(0), &mb, &env, p, true);
    let mut missing_tree = plan.clone();
    missing_tree.literal.pop();
    assert!(matches!(write(&missing_tree), Err(Error::InvalidIr(_))));
    let mut missing_switch = plan.clone();
    missing_switch.switches[0] = None;
    assert!(matches!(write(&missing_switch), Err(Error::InvalidIr(_))));
    let mut short_switches = plan.clone();
    if let Some(side) = short_switches.switches[0].as_mut() {
        side.plan.switches.clear();
    }
    assert!(matches!(write(&short_switches), Err(Error::InvalidIr(_))));
    let mut wrong_code = plan.clone();
    wrong_code.literal[0] = CodeTable::new(PrefixCode::Single(b'z'.into()), 256);
    assert!(matches!(write(&wrong_code), Err(Error::InvalidIr(_))));
    let mut no_commands = plan;
    no_commands.command.clear();
    assert!(matches!(write(&no_commands), Err(Error::InvalidIr(_))));
}

#[test]
fn every_effort_is_exact_and_never_larger() {
    let data = sample();
    let mb = two_tree_block(&data);
    let stream = Stream {
        window_bits: 16,
        meta_blocks: vec![MetaBlock::Compressed(Box::new(mb.clone()))],
    };
    let env = MetaBlockEnv {
        data: &data,
        start: 0,
        window_bits: 16,
    };
    let fast = SerializeOptions::default();
    let base = serialize_with(&stream, &fast).unwrap().len();
    for effort in [CodeEffort::Exact, CodeEffort::Search] {
        let opts = SerializeOptions {
            code_effort: effort,
            allow_uncompressed: false,
            ..SerializeOptions::strongest()
        };
        let (bytes, reports) = serialize_report(&stream, &opts).unwrap();
        assert!(bytes.len() <= base);
        let cost = meta_block_cost(&mb, &env, &opts).unwrap();
        assert_eq!(cost.total(), reports[0].bits);
        assert_eq!(stream_bits(&stream, &opts).unwrap(), bytes.len() as u64 * 8);
        let back = crate::decode(&bytes, &Limits::default()).unwrap();
        assert_eq!(back, data);
    }
}

/// One insert-only command over four literal block types and 256 trees
/// (one per context) of pseudo-random literals: many codes with large
/// definitions, the shape of the slowest fuzz inputs.
fn many_tree_block(data: &[u8]) -> CompressedMetaBlock {
    let blocks = data.len() / 100;
    CompressedMetaBlock {
        commands: vec![Command {
            insert_len: data.len() as u32,
            copy_len: 0,
            distance: 0,
            dist_symbol: DistSymbol::Implicit,
        }],
        literals: data.to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit {
            num_types: 4,
            types: (0..blocks).map(|i| (i % 4) as u8).collect(),
            lengths: vec![100; blocks],
        },
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(0),
        context_modes: vec![ContextMode::Lsb6; 4],
        literal_context_map: (0..=255u8).collect(),
        distance_context_map: vec![0; 4],
        codes: None,
    }
}

/// Work spent by the strongest search on `mb` over `data`, the bits of the
/// fast plan, and whether the budget ran out; checks the plan's cost.
fn search_work(mb: &CompressedMetaBlock, data: &[u8]) -> (u64, u64, bool) {
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    let fast = SerializeOptions::default();
    let mut planner = Planner::new(mb, env, Work::unlimited());
    let (_, default) = planner.choose(fast).unwrap();
    let bits = default.bit_len();
    let opts = SerializeOptions::strongest();
    let mut planner = Planner::new(mb, env, Work::unlimited());
    let (plan, cost) = planner.choose(opts).unwrap();
    assert!(cost.bit_len() <= bits);
    let mut sink = BitCounter::new(0);
    write_compressed(&mut sink, mb, &env, &plan, false).unwrap();
    assert_eq!(sink.bit_len(), cost.bit_len());
    (planner.work.spent(), bits, planner.work.exhausted())
}

#[test]
fn search_work_is_bounded_by_the_meta_block_size() {
    let mut seed = 1u64;
    let data: Vec<u8> = (0..6000)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            b'a' + ((seed >> 33) % 40) as u8
        })
        .collect();
    let mb = many_tree_block(&data);
    // The same block at the start of an input above the small-input size.
    let mut long = data.clone();
    long.resize(SMALL_INPUT + 1, b'a');
    let (spent, bits, exhausted) = search_work(&mb, &long);
    assert!(exhausted, "the budget binds on this block");
    let bound = bits * WORK_PER_BIT + WORK_CODE_CAP;
    assert!(spent <= bound, "{spent} units for {bits} bits");
    let (spent, bits, _) = search_work(&mb, &data);
    let bound = bits * WORK_PER_BIT + WORK_CODE_CAP;
    assert!(
        spent <= bound * SMALL_INPUT_WORK_FACTOR,
        "{spent} units for {bits} bits of a small input"
    );
}

#[test]
fn uncompressed_sizes() {
    assert_eq!(uncompressed_bits(0, 1), 20 + 4 + 8);
    assert_eq!(uncompressed_bits(4, 1), 20 + 8);
    assert_eq!(uncompressed_bits(0, 1 << 24), 28 + 4 + (8 << 24));
}

#[test]
fn empty_stream() {
    let s = Stream {
        window_bits: 16,
        meta_blocks: vec![],
    };
    assert_eq!(serialize(&s).unwrap(), vec![0x06]);
    assert_eq!(stream_bits(&s, &SerializeOptions::default()).unwrap(), 8);
    let cost = CostBreakdown {
        header: 1,
        literals: 2,
        ..CostBreakdown::default()
    };
    assert_eq!(cost.total(), 3);
}

/// One insert-only meta-block of `data` with a single block type and one tree per category.
fn plain_block(data: &[u8]) -> CompressedMetaBlock {
    let n = data.len() as u32;
    CompressedMetaBlock {
        commands: vec![Command {
            insert_len: n,
            copy_len: 0,
            distance: 0,
            dist_symbol: DistSymbol::Implicit,
        }],
        literals: data.to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit::single(n),
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(0),
        context_modes: vec![ContextMode::Lsb6],
        literal_context_map: vec![0; 64],
        distance_context_map: vec![0; 4],
        codes: None,
    }
}

#[test]
fn a_trailing_empty_meta_block_does_not_move_the_last_flag() {
    let data = sample();
    let full = plain_block(&data);
    let empty = CompressedMetaBlock {
        commands: Vec::new(),
        literals: Vec::new(),
        literal_split: BlockSplit::single(0),
        command_split: BlockSplit::single(0),
        ..plain_block(&[])
    };
    let one = Stream {
        window_bits: 16,
        meta_blocks: vec![MetaBlock::Compressed(Box::new(full.clone()))],
    };
    let two = Stream {
        window_bits: 16,
        meta_blocks: vec![
            MetaBlock::Compressed(Box::new(full)),
            MetaBlock::Compressed(Box::new(empty)),
        ],
    };
    let opts = SerializeOptions {
        allow_uncompressed: false,
        ..SerializeOptions::default()
    };
    let (bytes, reports) = serialize_report(&two, &opts).unwrap();
    assert_eq!(reports[1].encoding, BlockEncoding::Omitted);
    assert_eq!(reports[1].bits, 0);
    assert_eq!(reports[0].encoding, BlockEncoding::Compressed);
    // The empty block is dropped and the data block closes the stream by itself.
    assert_eq!(bytes, serialize_with(&one, &opts).unwrap());
    assert_eq!(crate::decode(&bytes, &Limits::default()).unwrap(), data);
}

#[test]
fn compressed_wins_a_size_tie_against_uncompressed() {
    let compressed_only = SerializeOptions {
        allow_uncompressed: false,
        ..SerializeOptions::default()
    };
    let either = SerializeOptions {
        allow_uncompressed: true,
        ..SerializeOptions::default()
    };
    let mut ties = 0;
    let mut raw_wins = 0;
    for modulus in [16u32, 64, 128, 200] {
        for n in 1..=330u32 {
            let data: Vec<u8> = (0..n).map(|i| (i * 37 % modulus) as u8).collect();
            let compressed = Stream {
                window_bits: 16,
                meta_blocks: vec![MetaBlock::Compressed(Box::new(plain_block(&data)))],
            };
            let raw = Stream {
                window_bits: 16,
                meta_blocks: vec![MetaBlock::Uncompressed(data.clone())],
            };
            let c = serialize_with(&compressed, &compressed_only).unwrap().len();
            let u = serialize_with(&raw, &either).unwrap().len();
            let (bytes, reports) = serialize_report(&compressed, &either).unwrap();
            let want = if u < c {
                BlockEncoding::Uncompressed
            } else {
                BlockEncoding::Compressed
            };
            assert_eq!(reports[0].encoding, want, "modulus {modulus} length {n}");
            assert_eq!(bytes.len(), c.min(u));
            ties += usize::from(u == c);
            raw_wins += usize::from(u < c);
        }
    }
    assert!(ties > 0, "no tie found; widen the sweep");
    assert!(raw_wins > 0);
}

fn planner_over<'a>(mb: &'a CompressedMetaBlock, data: &'a [u8]) -> Planner<'a> {
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    Planner::new(mb, env, Work::unlimited())
}

#[test]
fn equal_cost_candidates_keep_the_optimal_code() {
    // The optimal code and the code of the smoothed histogram cost the same: the first stays.
    let hist: [u32; 40] = [
        0, 1, 0, 1, 0, 5, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 3, 3, 4, 3, 4, 3, 3, 4, 3, 3, 4, 4, 3, 3,
        1, 1, 0, 1, 41, 40, 40, 40, 6, 6,
    ];
    let want = vec![
        0u8, 8, 0, 8, 0, 5, 5, 5, 5, 5, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        7, 7, 0, 7, 3, 3, 3, 3, 5, 5,
    ];
    let data = sample();
    let mb = two_tree_block(&data);
    let mut planner = planner_over(&mb, &data);
    for effort in [CodeEffort::Fast, CodeEffort::Exact] {
        let table = planner.best_table(&hist, 40, effort).unwrap();
        assert_eq!(
            table.code(),
            &PrefixCode::Lengths(want.clone()),
            "{effort:?}"
        );
    }
}

#[test]
fn searched_tables_are_cached_per_histogram() {
    let data = sample();
    let mb = two_tree_block(&data);
    let mut hist = vec![0u32; 64];
    for (i, h) in hist.iter_mut().enumerate() {
        *h = 1 + (i as u32 * 7) % 23;
    }
    let mut planner = planner_over(&mb, &data);
    let first = planner.best_table(&hist, 64, CodeEffort::Search).unwrap();
    let spent = planner.work.spent();
    assert!(spent > 0);
    // The second request is answered from the cache and spends nothing.
    let second = planner.best_table(&hist, 64, CodeEffort::Search).unwrap();
    assert_eq!(planner.work.spent(), spent);
    assert_eq!(first.code(), second.code());
    // A different alphabet, effort, or histogram is a different entry.
    planner.best_table(&hist, 65, CodeEffort::Search).unwrap();
    assert!(planner.work.spent() > spent);
    // Without a cache hit every Fast request recomputes but never charges work.
    let spent = planner.work.spent();
    planner.best_table(&hist, 64, CodeEffort::Fast).unwrap();
    planner.best_table(&hist, 64, CodeEffort::Fast).unwrap();
    assert_eq!(planner.work.spent(), spent);
}

/// `abc` inserted, then `abcabc` copied from distance 3: every category codes something.
fn copy_block() -> CompressedMetaBlock {
    CompressedMetaBlock {
        commands: vec![Command {
            insert_len: 3,
            copy_len: 6,
            distance: 3,
            dist_symbol: DistSymbol::Explicit,
        }],
        literals: b"abc".to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit::single(3),
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(1),
        context_modes: vec![ContextMode::Lsb6],
        literal_context_map: vec![0; 64],
        distance_context_map: vec![0; 4],
        codes: None,
    }
}

/// The prefix codes of `plan`, as an IR would store them.
fn codes_of(plan: &Plan) -> PrefixCodes {
    let side = |s: &Option<crate::encode::plan::SwitchSide>| {
        s.as_ref().map(|s| BlockSwitchCodes {
            types: s.types.code().clone(),
            counts: s.counts.code().clone(),
        })
    };
    let all = |t: &[CodeTable]| t.iter().map(|c| c.code().clone()).collect();
    PrefixCodes {
        literal_switch: side(&plan.switches[0]),
        command_switch: side(&plan.switches[1]),
        distance_switch: side(&plan.switches[2]),
        literal: all(&plan.literal),
        command: all(&plan.command),
        distance: all(&plan.distance),
    }
}

fn kept_from(mb: &CompressedMetaBlock, data: &[u8], codes: &PrefixCodes) -> Option<Plan> {
    let mut planner = planner_over(mb, data);
    planner.kept(Kept::Ir(codes), CodeEffort::Fast).unwrap()
}

#[test]
fn kept_codes_must_code_every_category() {
    let data = b"abcabcabc";
    let mb = copy_block();
    let mut planner = planner_over(&mb, data);
    let plan = planner.built(CodeEffort::Fast, TypeOrder::Next).unwrap();
    let good = codes_of(&plan);
    let kept = kept_from(&mb, data, &good).unwrap();
    assert_eq!(codes_of(&kept), good);
    // Each category in turn gets a code that lacks a symbol it needs.
    let mut bad = good.clone();
    bad.literal[0] = PrefixCode::Single(b'z'.into());
    assert!(kept_from(&mb, data, &bad).is_none(), "literal");
    let mut bad = good.clone();
    let used = match &good.command[0] {
        PrefixCode::Single(s) => *s,
        PrefixCode::Lengths(l) => u16::try_from(l.iter().position(|&x| x != 0).unwrap()).unwrap(),
    };
    bad.command[0] = PrefixCode::Single(u16::from(used == 0));
    assert!(kept_from(&mb, data, &bad).is_none(), "command");
    let mut bad = good.clone();
    bad.distance[0] = PrefixCode::Single(0);
    assert!(kept_from(&mb, data, &bad).is_none(), "distance");
}

#[test]
fn kept_switch_codes_must_both_be_valid() {
    let data = sample();
    let mb = two_tree_block(&data);
    let mut planner = planner_over(&mb, &data);
    let plan = planner.built(CodeEffort::Fast, TypeOrder::Next).unwrap();
    let good = codes_of(&plan);
    assert!(kept_from(&mb, &data, &good).is_some());
    let side = good.literal_switch.clone().unwrap();
    // Four type symbols for two block types, 26 count symbols: a code of the wrong size or
    // with a Kraft sum other than one is rejected, whichever of the pair is wrong.
    let bad_types = PrefixCode::Lengths(vec![1, 1, 1, 1]);
    let bad_counts = PrefixCode::Lengths(vec![1; 26]);
    for (types, counts) in [
        (bad_types.clone(), side.counts.clone()),
        (side.types.clone(), bad_counts.clone()),
        (bad_types, bad_counts),
    ] {
        let mut codes = good.clone();
        codes.literal_switch = Some(BlockSwitchCodes { types, counts });
        assert!(kept_from(&mb, &data, &codes).is_none());
    }
}
