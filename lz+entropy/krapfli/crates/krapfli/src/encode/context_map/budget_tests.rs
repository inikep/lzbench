// SPDX-License-Identifier: MIT
//! How the context map search behaves when its work budget runs out.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "small test inputs"
)]

use super::*;

/// A map whose trees are numbered against first appearance, so renumbering helps.
fn shuffled() -> Vec<u8> {
    (0..640u32)
        .map(|i| [5u8, 5, 3, 0, 5, 1, 4, 2][(i / 9 % 8) as usize])
        .collect()
}

fn sparse() -> Vec<u8> {
    let mut v = vec![0u8; 900];
    for i in (0..900).step_by(37) {
        v[i] = 1 + (i % 3) as u8;
    }
    v
}

#[test]
fn refine_without_work_never_gets_worse_and_never_beats_the_full_search() {
    let map = sparse();
    let start = variant(&map, 4, 2, false).unwrap();
    let none = refine(&map, start.clone(), CodeEffort::Exact, &mut Work::new(0));
    let full = refine(
        &map,
        start.clone(),
        CodeEffort::Exact,
        &mut Work::unlimited(),
    );
    assert!(none.bits <= start.bits);
    assert!(full.bits <= none.bits);
    assert_eq!((none.rle_max, none.imtf), (start.rle_max, start.imtf));
}

#[test]
fn refine_charges_one_unit_per_value_per_round() {
    let map = sparse();
    let start = variant(&map, 4, 2, false).unwrap();
    let mut work = Work::unlimited();
    let _ = refine(&map, start, CodeEffort::Exact, &mut work);
    let rounds = work.spent() / map.len() as u64;
    assert!((1..=MAP_ROUNDS as u64).contains(&rounds), "{rounds}");
    assert_eq!(work.spent() % map.len() as u64, 0);
}

#[test]
fn searched_without_work_returns_the_best_refined_variant() {
    let map = shuffled();
    let variants = Variants::refined(map, 6, &mut Work::unlimited()).unwrap();
    let best = variants.refined.first().unwrap();
    let mut work = Work::new(0);
    let out = variants.searched(&mut work).unwrap();
    assert_eq!(work.spent(), 0);
    assert_eq!(out.bits, best.bits);
    assert_eq!((out.rle_max, out.imtf), (best.rle_max, best.imtf));
}

#[test]
fn an_exhausted_search_falls_back_to_the_exact_encoding() {
    let map = shuffled();
    let exact = encode_context_map(&map, 6, CodeEffort::Exact, &mut Work::unlimited()).unwrap();
    let mut work = Work::new(0);
    let searched = encode_context_map(&map, 6, CodeEffort::Search, &mut work).unwrap();
    assert_eq!(searched.bits, exact.bits);
    assert_eq!(searched.order.len(), 0);
    assert_eq!(work.spent(), 0);
    // More work never makes the result larger.
    let full = encode_context_map(&map, 6, CodeEffort::Search, &mut Work::unlimited()).unwrap();
    assert!(full.bits <= exact.bits);
}

#[test]
fn a_single_run_of_zeros_has_no_renumbering_candidates() {
    // Trees already in first-appearance order: the search stops after the plain map.
    let map = vec![0u8, 0, 1, 1, 1, 2, 2, 0, 0, 0];
    let mut work = Work::unlimited();
    let out = encode_context_map(&map, 3, CodeEffort::Search, &mut work).unwrap();
    assert_eq!(out.order.len(), 0);
}

#[test]
fn zero_runs_longer_than_the_limit_and_empty_runs_tokenize_exactly() {
    let mut out = Vec::new();
    push_zero_run(&mut out, 0, 2);
    assert_eq!(out.len(), 0);
    push_zero_run(&mut out, 0, 0);
    assert_eq!(out.len(), 0);
    // A single zero is symbol 0 with no extra bits.
    push_zero_run(&mut out, 1, 1);
    assert_eq!(out, vec![(0, 0)]);
    let mut out = Vec::new();
    push_zero_run(&mut out, 3, 1);
    assert_eq!(out, vec![(1, 1)]);
    let mut out = Vec::new();
    // longest = 3 for rle_max 1; a run of 5 is one full token (1, 1) then a run of 2.
    push_zero_run(&mut out, 5, 1);
    assert_eq!(out, vec![(1, 1), (1, 0)]);
}
