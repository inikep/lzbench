// SPDX-License-Identifier: MIT
//! Tests of the merge and split passes on real meta-blocks.
#![allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "tests build fixtures with simple arithmetic"
)]

use super::*;
use krapfli::Limits;
use krapfli::ir::{BlockSplit, Command, ContextMode, DistSymbol, DistanceParams, Stream};
use krapfli::tables::MAX_META_BLOCK_LEN;

/// `len` bytes in `regimes` equal runs, each from its own 32-letter alphabet.
fn regimes(len: usize, regimes: usize) -> Vec<u8> {
    let mut state = 7u64;
    let alphabets = [b'a', 0x80, b'0' - 8, 0xc0];
    (0..len)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let r = u8::try_from(state >> 59).unwrap();
            alphabets[i * regimes / len % 4] + r
        })
        .collect()
}

fn stream(data: &[u8]) -> Stream {
    let params = krapfli_cref::Params::new(5, 20).unwrap();
    let bytes = krapfli_cref::compress(data, &params).unwrap();
    krapfli::parse(&bytes, &Limits::unlimited()).unwrap()
}

fn items(s: &Stream) -> Vec<Item> {
    let (_, traces) = krapfli::interpret::execute(s, &Limits::unlimited()).unwrap();
    s.meta_blocks
        .iter()
        .zip(&traces)
        .map(|(block, t)| Item {
            block: block.clone(),
            start: t.start,
            len: t.end - t.start,
            dirty: false,
            caches: None,
        })
        .collect()
}

fn ctx(data: &[u8], plan: Plan) -> Ctx<'_> {
    Ctx {
        data,
        window_bits: 20,
        screen: Effort { level: 1, seed: 0 },
        plan,
    }
}

fn plan(split_depth: u32, refine_steps: u32, min_split_len: usize) -> Plan {
    Plan {
        merge: true,
        split_candidates: 7,
        split_top: 2,
        split_depth,
        refine_steps,
        min_split_len,
    }
}

fn spans(items: &[Item]) -> Vec<(usize, usize)> {
    items.iter().map(|i| (i.start, i.len)).collect()
}

/// The spans after the split pass of one meta-block of `data` under `plan`.
fn split_spans(data: &[u8], plan: Plan) -> Vec<(usize, usize)> {
    let s = stream(data);
    assert_eq!(spans(&items(&s)), [(0, data.len())]);
    spans(&split_pass(items(&s), &ctx(data, plan)).unwrap())
}

#[test]
fn split_pass_takes_the_cheapest_cut_and_refines_it() {
    let two = regimes(40_000, 2);
    assert_eq!(
        split_spans(&two, plan(1, 0, 4096)),
        [(0, 35_604), (35_604, 4396)]
    );
    assert_eq!(
        split_spans(&two, plan(1, 2, 4096)),
        [(0, 33_658), (33_658, 6342)]
    );
    let four = regimes(40_000, 4);
    assert_eq!(
        split_spans(&four, plan(1, 0, 4096)),
        [(0, 19_638), (19_638, 20_362)]
    );
    assert_eq!(
        split_spans(&four, plan(1, 2, 4096)),
        [(0, 19_917), (19_917, 20_083)]
    );
}

#[test]
fn split_pass_stops_at_the_depth_and_the_minimum_length() {
    let two = regimes(40_000, 2);
    assert_eq!(
        split_spans(&two, plan(3, 2, 4096)),
        [(0, 16_780), (16_780, 16_878), (33_658, 6342)]
    );
    assert_eq!(split_spans(&two, plan(0, 2, 4096)), [(0, 40_000)]);
    assert_eq!(split_spans(&two, plan(1, 2, 50_000)), [(0, 40_000)]);
}

#[test]
fn merge_pass_joins_halves_that_are_cheaper_together() {
    let two = regimes(40_000, 2);
    let s = stream(&two);
    let c = ctx(&two, plan(1, 0, 4096));
    let halves = split_pass(items(&s), &c).unwrap();
    assert_eq!(halves.len(), 2);
    let merged = merge_pass(halves, &c).unwrap();
    assert_eq!(spans(&merged), [(0, 40_000)]);
    assert!(merged[0].dirty && merged[0].caches.is_none());
}

#[test]
fn plans_by_effort_band() {
    let plan = |level| {
        let p = Plan::for_effort(&Effort { level, seed: 0 });
        (
            p.split_candidates,
            p.split_top,
            p.split_depth,
            p.refine_steps,
        )
    };
    assert_eq!(plan(1), (3, 1, 1, 0));
    assert_eq!(plan(2), (7, 2, 2, 2));
    assert_eq!(plan(10), (7, 2, 2, 2));
    assert_eq!(plan(11), (15, 3, 3, 3));
    assert_eq!(plan(100), (15, 3, 3, 3));
    assert_eq!(plan(101), (31, 4, 4, 4));
}

#[test]
fn no_cut_before_the_first_command() {
    let cmd = Command {
        insert_len: 1,
        copy_len: 3,
        distance: 1,
        dist_symbol: DistSymbol::Explicit,
    };
    let mb = CompressedMetaBlock {
        commands: Vec::from([cmd]),
        literals: b"a".to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit::single(1),
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(1),
        context_modes: Vec::from([ContextMode::Lsb6]),
        literal_context_map: Vec::from([0; 64]),
        distance_context_map: Vec::from([0; 4]),
        codes: None,
    };
    // Fewer output bytes (4) than parts (8): the first target is at offset 0.
    assert_eq!(candidate_cuts(&mb, 7), Vec::<usize>::new());
}

/// Two halves that merge do so only if the result fits one meta-block.
#[test]
fn merge_pass_respects_the_meta_block_size_limit() {
    let two = regimes(40_000, 2);
    let s = stream(&two);
    let c = ctx(&two, plan(1, 0, 4096));
    let halves = split_pass(items(&s), &c).unwrap();
    assert_eq!(halves.len(), 2);
    let limit = usize::try_from(MAX_META_BLOCK_LEN).unwrap();
    // The recorded length alone decides, so pretend the first half is huge.
    let merged = |total: usize| {
        let mut pair = halves.clone();
        pair[0].len = total - pair[1].len;
        merge_pass(pair, &c).unwrap().len()
    };
    assert_eq!(merged(limit), 1);
    assert_eq!(merged(limit + 1), 2);
}

/// A meta-block of one part per entry of `alphabets`: `commands` commands of
/// `insert` literals (from the `count` bytes starting at `base`) and a copy of
/// the last four bytes. Every part draws the same symbol sequence.
fn parts(alphabets: &[(u8, u8)], commands: usize, insert: u32) -> (Vec<u8>, CompressedMetaBlock) {
    let (mut data, mut literals) = (Vec::new(), Vec::new());
    let mut list = Vec::new();
    for &(base, count) in alphabets {
        let mut state = 7u64;
        for _ in 0..commands {
            for _ in 0..insert {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let byte = base + u8::try_from(state >> 59).unwrap() % count;
                data.push(byte);
                literals.push(byte);
            }
            data.extend_from_within(data.len() - 4..);
            list.push(Command {
                insert_len: insert,
                copy_len: 4,
                distance: 4,
                dist_symbol: DistSymbol::Explicit,
            });
        }
    }
    let count = u32::try_from(list.len()).unwrap();
    let block = CompressedMetaBlock {
        literal_split: BlockSplit::single(u32::try_from(literals.len()).unwrap()),
        command_split: BlockSplit::single(count),
        distance_split: BlockSplit::single(count),
        commands: list,
        literals,
        distance_params: DistanceParams::default(),
        context_modes: Vec::from([ContextMode::Lsb6]),
        literal_context_map: Vec::from([0; 64]),
        distance_context_map: Vec::from([0; 4]),
        codes: None,
    };
    (data, block)
}

/// The exact bits of the two entropy-optimized halves of `mb` cut before
/// command `at`.
fn cut_bits(mb: &CompressedMetaBlock, at: usize, c: &Ctx<'_>) -> u64 {
    let mut cut = price_cut(mb, at, 0, c).unwrap().unwrap();
    polish_cut(&mut cut, 0, c).unwrap();
    cut.bits
}

/// The output lengths of the halves [`best_split`] picks, if it splits.
fn halves(mb: &CompressedMetaBlock, c: &Ctx<'_>) -> Option<(usize, usize)> {
    best_split(mb, 0, c)
        .unwrap()
        .map(|(left, right)| (left.len, right.len))
}

fn tie_plan(split_candidates: usize, refine_steps: u32) -> Plan {
    Plan {
        split_candidates,
        split_top: 4,
        ..plan(1, refine_steps, 0)
    }
}

#[test]
fn a_split_that_only_equals_the_whole_is_not_taken() {
    let (data, mb) = parts(&[(b'a', 24), (0x80, 24)], 8, 6);
    let c = ctx(&data, tie_plan(1, 0));
    assert_eq!(candidate_cuts(&mb, 1), [8]);
    assert_eq!(cut_bits(&mb, 8, &c), c.bits(&mb, 0).unwrap());
    assert_eq!(halves(&mb, &c), None);
}

#[test]
fn of_two_equally_cheap_cuts_the_first_is_taken() {
    let (data, mb) = parts(&[(b'a', 32), (0x80, 32), (b'a', 32)], 7, 10);
    let c = ctx(&data, tie_plan(2, 0));
    assert_eq!(cut_bits(&mb, 7, &c), cut_bits(&mb, 14, &c));
    assert_eq!(halves(&mb, &c), Some((98, 196)));
}

#[test]
fn refining_does_not_move_to_an_equally_cheap_cut() {
    let (data, mb) = parts(&[(b'a', 32), (0x80, 32), (b'a', 32)], 24, 16);
    let c = ctx(&data, tie_plan(2, 3));
    assert_eq!(cut_bits(&mb, 60, &c), cut_bits(&mb, 63, &c));
    assert_eq!(halves(&mb, &c), Some((1200, 240)));
}
