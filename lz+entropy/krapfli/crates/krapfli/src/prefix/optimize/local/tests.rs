// SPDX-License-Identifier: MIT
//! Direct tests of the move generation of the local search, on hand-built states.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing
)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]

use super::*;
use crate::ir::PrefixCode;
use crate::prefix::kraft_sum;

const FLAT: TokenCosts = [4; 18];

fn kraft(len: &[u8]) -> Option<u64> {
    kraft_sum(len)
}

#[test]
fn counts_and_lengths_lists() {
    let hist = [9u32, 4, 0, 6, 1];
    let mut work = Work::unlimited();
    let s = Search::new(&hist, vec![2, 2, 0, 3, 1], &FLAT, &mut work);
    assert_eq!(
        (s.count(0), s.count(1), s.count(3), s.count(9)),
        (9, 4, 6, 0)
    );
    // Symbols with a length, by length, in increasing count; unused lengths are not listed.
    assert_eq!(s.by_len[0], Vec::<usize>::new());
    assert_eq!(s.by_len[1], vec![4]);
    assert_eq!(s.by_len[2], vec![1, 0]);
    assert_eq!(s.by_len[3], vec![3]);
    assert_eq!(s.by_len.len(), 16);
}

#[test]
fn set_changes_the_working_length_only() {
    let hist = [1u32; 4];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![2, 2, 2, 2], &FLAT, &mut work);
    s.set(2, 5);
    s.set(40, 5);
    assert_eq!(s.len, vec![2, 2, 5, 2]);
    assert_eq!(s.base, vec![2, 2, 2, 2]);
}

#[test]
fn enqueue_adds_each_index_once() {
    let mut queue = VecDeque::new();
    let mut queued = vec![false, false, true];
    enqueue(&mut queue, &mut queued, 1);
    enqueue(&mut queue, &mut queued, 1);
    enqueue(&mut queue, &mut queued, 2);
    enqueue(&mut queue, &mut queued, 7);
    assert_eq!(queue, VecDeque::from([1]));
    assert_eq!(queued, vec![false, true, true]);
}

fn targets_of(hist: &[u32], len: &[u8], i: usize) -> Vec<u8> {
    let mut work = Work::unlimited();
    Search::new(hist, len.to_vec(), &FLAT, &mut work).targets(i)
}

#[test]
fn targets_of_used_symbols() {
    // Neighbors' lengths and one step either way, without repeats.
    assert_eq!(targets_of(&[1, 1, 1], &[3, 4, 3], 1), vec![3, 5]);
    // A used symbol never moves to length 0.
    assert_eq!(targets_of(&[1, 1, 1], &[2, 0, 2], 0), vec![1, 3]);
    assert_eq!(targets_of(&[1, 1], &[1, 1], 0), vec![2]);
    // The longest length is 15.
    assert_eq!(targets_of(&[1, 1], &[15, 15], 0), vec![14]);
    assert_eq!(targets_of(&[1, 1, 1], &[14, 15, 14], 1), vec![14]);
    // The first symbol has no left neighbor, the last no right neighbor.
    assert_eq!(targets_of(&[1, 1, 1], &[5, 2, 7], 0), vec![2, 4, 6]);
    assert_eq!(targets_of(&[1, 1, 1], &[5, 2, 7], 2), vec![2, 6, 8]);
}

#[test]
fn targets_of_unused_symbols() {
    // An unused symbol may be dropped (length 0) and sits between used ones.
    assert_eq!(targets_of(&[4, 0, 4], &[2, 0, 2], 1), vec![2]);
    assert_eq!(targets_of(&[4, 0, 4], &[2, 3, 2], 1), vec![2, 4, 0]);
    assert_eq!(targets_of(&[0, 5], &[1, 1], 0), vec![0, 2]);
    assert_eq!(targets_of(&[0, 5, 5], &[3, 1, 1], 0), vec![1, 2, 4, 0]);
}

/// Eight symbols over lengths 4 and 5; symbols 3 and 6 are unused with length 5.
fn eight() -> (Vec<u32>, Vec<u8>) {
    (vec![9, 1, 5, 0, 7, 2, 0, 3], vec![4, 4, 4, 5, 4, 4, 5, 4])
}

#[test]
fn options_pick_the_cheapest_symbols() {
    let (hist, len) = eight();
    let mut work = Work::unlimited();
    let s = Search::new(&hist, len, &FLAT, &mut work);
    // Length 4 by increasing count: 1, 5, 7, 2, 4, 0. Length 5: the unused 3 and 6.
    assert_eq!(s.by_len[4], vec![1, 5, 7, 2, 4, 0]);
    assert_eq!(s.by_len[5], vec![3, 6]);
    // Freeing 2^10 lengthens a length 4 symbol, cheapest first (three of them), or drops an
    // unused length 5 symbol.
    assert_eq!(
        s.options(true, 10, &[]),
        vec![(1, 5), (5, 5), (7, 5), (3, 0)]
    );
    // Symbols already changed are skipped.
    assert_eq!(
        s.options(true, 10, &[(1, 4), (3, 5)]),
        vec![(5, 5), (7, 5), (2, 5), (6, 0)]
    );
    // Consuming 2^11 shortens a length 4 symbol, most frequent first.
    assert_eq!(s.options(false, 11, &[]), vec![(0, 3), (4, 3), (2, 3)]);
    // No length 1 symbols to lengthen, no length 1 symbols to shorten.
    assert_eq!(s.options(true, 13, &[]), vec![]);
    assert_eq!(s.options(false, 14, &[]), vec![]);
    assert_eq!(s.options(true, 15, &[]), vec![]);
}

#[test]
fn options_at_the_extreme_lengths() {
    let hist = [5u32, 4, 3, 2];
    let mut work = Work::unlimited();
    let s = Search::new(&hist, vec![1, 2, 3, 3], &FLAT, &mut work);
    // Length 1 -> 2 frees 2^13; length 2 -> 1 is the shortest move: consuming 2^14.
    assert_eq!(s.options(true, 13, &[]), vec![(0, 2)]);
    assert_eq!(s.options(false, 13, &[]), vec![(1, 1)]);
    assert_eq!(s.options(false, 14, &[]), vec![]);
    assert_eq!(s.options(true, 14, &[]), vec![]);
    // An unused symbol is lengthened like any other, and removed only through a longer length.
    let hist = [0u32, 4, 3, 2];
    let mut work = Work::unlimited();
    let s = Search::new(&hist, vec![1, 2, 3, 3], &FLAT, &mut work);
    assert_eq!(s.options(true, 13, &[]), vec![(0, 2)]);
    assert_eq!(s.options(true, 13, &[(0, 1)]), vec![]);
    let hist = [4u32, 0, 3, 2];
    let mut work = Work::unlimited();
    let s = Search::new(&hist, vec![1, 2, 3, 3], &FLAT, &mut work);
    // Removing the unused length 2 symbol frees 2^13 as well, after the length 1 candidate.
    assert_eq!(s.options(true, 13, &[]), vec![(0, 2), (1, 0)]);
}

#[test]
fn savings_bounds() {
    let (hist, len) = eight();
    let mut work = Work::unlimited();
    let s = Search::new(&hist, len, &FLAT, &mut work);
    // 2^11 shortens a length 4 symbol: the busiest has 9. Splitting into two length 5 symbols
    // (the unused ones) is worth less.
    assert_eq!(s.max_saving(1 << 11), 9);
    // The sum over the set bits: 2^11 (9 at length 4) and 2^10 (length 5: 0, or 2 * 0).
    assert_eq!(s.max_saving((1 << 11) | (1 << 10)), 9);
    assert_eq!(s.max_saving(0), 0);
    // Bit 12 asks for length 3; none exists, deeper levels count double per level.
    // top(4) * 2 = 18 beats top(3) = 0.
    assert_eq!(s.max_saving(1 << 12), 18);
    // Bit 13 uses length 2 (none), top(4) * 4 = 36.
    assert_eq!(s.max_saving(1 << 13), 36);
    assert_eq!(s.repair_saving(-(1 << 11)), 9);
    assert_eq!(s.repair_saving(1 << 11), 0);
    assert_eq!(s.repair_saving(0), 0);
}

#[test]
fn joins_follow_the_scoring_windows() {
    let hist = [1u32; 10];
    let mut work = Work::unlimited();
    let s = Search::new(&hist, vec![1, 1, 2, 2, 2, 0, 0, 3, 3, 3], &FLAT, &mut work);
    assert_eq!(s.window_end(0), 2);
    assert_eq!(s.window_end(3), 5);
    assert_eq!(s.window_end(4), 10);
    assert_eq!(s.window_end(9), 10);
    let span = Span {
        first: 3,
        end: 5,
        from: 0,
        to: 1,
    };
    let got: Vec<bool> = (0..10).map(|j| s.joins(&[span], j)).collect();
    assert_eq!(
        got,
        [
            false, true, true, true, true, true, false, false, false, false
        ]
    );
    assert!(!s.joins(&[], 3));
    let far = Span {
        first: 8,
        end: 9,
        from: 0,
        to: 1,
    };
    assert!(s.joins(&[far, span], 6));
    assert!(s.joins(&[far, span], 9));
}

#[test]
fn compensating_a_shortened_symbol() {
    // Shortening symbol 0 from 1 to 2 would be a Kraft change of -2^13 (length 2 weighs less),
    // so another symbol must consume 2^13: the length 2 symbol becomes length 1.
    let hist = [8u32, 4, 2, 1];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![1, 2, 3, 3], &FLAT, &mut work);
    let mut undo = vec![(0usize, 1u8)];
    s.set(0, 2);
    assert!(s.compensate(weight(2) - weight(1), &mut undo));
    assert_eq!(s.len, vec![2, 1, 3, 3]);
    assert_eq!(undo, vec![(0, 1), (1, 2)]);
    assert_eq!(kraft(&s.len), Some(1 << 15));
    assert!(s.pending.is_some());
}

#[test]
fn compensating_a_lengthened_symbol_frees_space() {
    // Symbol 3 goes from 3 to 2: +2^12 of Kraft, so one length 3 symbol must become 4... or
    // a length 2 symbol lengthen. Only symbols 1 (length 2) and 2 (3) qualify.
    let hist = [8u32, 6, 1, 1];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![1, 3, 3, 2], &FLAT, &mut work);
    let mut undo = vec![(3usize, 2u8)];
    s.set(3, 1);
    // Kraft changed by +2^14 (length 1 weighs 2^14, length 2 weighs 2^13): must free 2^13.
    assert!(s.compensate(weight(1) - weight(2), &mut undo));
    assert_eq!(kraft(&s.len), Some(1 << 15));
    assert_eq!(undo.len(), 2);
    // Impossible changes are refused and leave no pending score.
    let mut undo = Vec::new();
    assert!(!s.compensate(1 << 16, &mut undo));
    assert!(!s.compensate(-(1 << 16), &mut undo));
    assert!(s.pending.is_none());
    assert_eq!(undo.len(), 0);
}

#[test]
fn a_half_chunk_pair_replaces_a_missing_whole_chunk() {
    // All four symbols have length 2. Shortening symbol 0 to length 1 needs 2^13 freed, but no
    // symbol has length 1 to lengthen; two length 2 symbols lengthen to 3 (2^12 each) instead.
    let hist = [10u32, 1, 2, 3];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![2, 2, 2, 2], &FLAT, &mut work);
    let mut undo = vec![(0usize, 2u8)];
    s.set(0, 1);
    assert!(s.compensate(weight(1) - weight(2), &mut undo));
    assert_eq!(kraft(&s.len), Some(1 << 15));
    assert_eq!(s.len[0], 1);
    assert_eq!(
        s.len
            .iter()
            .copied()
            .map(u32::from)
            .filter(|&l| l == 3)
            .sum::<u32>(),
        6
    );
    assert_eq!(undo.len(), 3);
    // A third level of splitting still works; a fourth does not.
    let hist = [10u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![4; 16], &FLAT, &mut work);
    let mut undo = vec![(0usize, 4u8)];
    s.set(0, 1);
    let ok = s.compensate(weight(1) - weight(4), &mut undo);
    assert_eq!(ok, kraft(&s.len) == Some(1 << 15));
}

#[test]
fn single_moves_and_acceptance() {
    // Counts 1, 1, 1, 100: the busiest symbol should take the shortest code.
    let hist = [1u32, 1, 1, 100];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![2, 2, 2, 2], &FLAT, &mut work);
    let changed = s.try_move(3, 1).unwrap();
    assert_eq!(s.base[3], 1);
    assert_eq!(kraft(&s.base), Some(1 << 15));
    assert!(changed.contains(&3));
    assert!(changed.len() >= 2);
    // The reverse move (lengthening the busiest symbol) is worse and is undone.
    let before = s.base.clone();
    assert_eq!(s.try_move(3, 3), None);
    assert_eq!(s.len, before);
    assert_eq!(s.base, before);
}

#[test]
fn a_tie_is_not_an_improvement() {
    // Two symbols of equal count: swapping lengths changes nothing, so no move is kept.
    let hist = [5u32, 5, 9, 9];
    let mut work = Work::unlimited();
    let mut s = Search::new(&hist, vec![2, 2, 2, 2], &FLAT, &mut work);
    assert_eq!(s.try_move(0, 3), None);
    assert_eq!(s.len, vec![2, 2, 2, 2]);
}

#[test]
fn run_improves_and_keeps_the_kraft_sum() {
    let hist = [1u32, 1, 1, 1, 1, 1, 1, 100, 100, 100, 100, 2, 2, 2, 2, 2];
    let mut work = Work::unlimited();
    let start = vec![4u8; 16];
    let found = Search::new(&hist, start.clone(), &FLAT, &mut work)
        .run()
        .unwrap();
    assert_eq!(kraft(&found), Some(1 << 15));
    let bits = |l: &[u8]| -> u64 {
        hist.iter()
            .zip(l)
            .map(|(&h, &x)| u64::from(h) * u64::from(x))
            .sum()
    };
    assert!(bits(&found) < bits(&start));
    assert!(work.spent() > 0);
    // Without work the search does not move.
    let mut none = Work::new(0);
    let same = Search::new(&hist, start.clone(), &FLAT, &mut none)
        .run()
        .unwrap();
    assert_eq!(same, start);
}

#[test]
fn run_from_an_optimal_code_stays_complete() {
    use crate::prefix::optimal_code;
    let hist = [
        10u32, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 1, 1, 2, 2, 3,
    ];
    let Some(PrefixCode::Lengths(start)) = optimal_code(&hist, 15) else {
        panic!("expected lengths");
    };
    let mut work = Work::unlimited();
    let found = Search::new(&hist, start, &FLAT, &mut work).run().unwrap();
    assert_eq!(kraft(&found), Some(1 << 15));
    assert!(found.iter().zip(&hist).all(|(&l, &h)| h == 0 || l != 0));
}
