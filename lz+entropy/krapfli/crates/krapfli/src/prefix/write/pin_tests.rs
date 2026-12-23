// SPDX-License-Identifier: MIT
//! Pinned choices of the prefix code definition encoder: tie breaking, exact effort, and the
//! run-length tokenization, on hand-built code lengths.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]

use super::*;

fn literal_tokens(lengths: &[u8]) -> Vec<(u8, u8)> {
    lengths.iter().map(|&l| (l, 0)).collect()
}

#[test]
fn ties_keep_the_first_candidate() {
    // Every variant of these codes costs the same; the plain literal tokens come first.
    let ties = [
        [vec![5u8; 8], vec![4; 4], vec![3; 4]].concat(),
        [vec![5u8; 12], vec![4; 10]].concat(),
    ];
    for lengths in ties {
        let code = PrefixCode::Lengths(lengths.clone());
        let PrefixCodeEncoding::Complex(fast) = choose_encoding(&code, 64) else {
            panic!("expected the complex form");
        };
        assert_eq!(fast.tokens, literal_tokens(&lengths));
        let exact = exact_complex(&lengths);
        assert_eq!(exact.tokens, literal_tokens(&lengths));
        assert_eq!(exact.bits, fast.bits);
    }
    assert_eq!(
        exact_complex(&[vec![5u8; 8], vec![4; 4], vec![3; 4]].concat()).bits,
        38
    );
}

#[test]
fn iterated_parse_beats_the_greedy_parses() {
    // The greedy run-length variants need 34 bits; re-parsing with the code they chose
    // finds a 33-bit encoding.
    let lengths = [vec![5u8; 24], vec![4; 4]].concat();
    let code = PrefixCode::Lengths(lengths.clone());
    assert_eq!(choose_encoding(&code, 28).bits(), 34);
    let enc = choose_encoding_with(&code, 28, CodeEffort::Exact);
    assert_eq!(enc.bits(), 33);
    assert_eq!(
        exact_complex(&lengths).tokens,
        [(5, 0), (5, 0), (16, 3), (16, 3), (4, 0), (16, 0)]
    );
    let found = iterate_parse(&lengths, FLAT_COSTS).unwrap();
    assert!(found.bits <= 34);
    let second = [vec![5u8; 6], vec![4; 13], vec![0; 13]].concat();
    assert_eq!(exact_complex(&second).bits, 31);
    assert_eq!(exact_complex(&second).tokens, literal_tokens(&second[..19]));
}

#[test]
fn exact_effort_prefers_a_cheaper_complex_form() {
    // Four symbols at the start of a 704 symbol alphabet: the simple form needs 45 bits,
    // the complex form far fewer.
    let mut l = vec![0u8; 704];
    l[..4].copy_from_slice(&[1, 2, 3, 3]);
    let code = PrefixCode::Lengths(l.clone());
    let simple_bits = simple_from_lengths(&l, 704).unwrap().bits();
    assert_eq!(simple_bits, 45);
    let enc = choose_encoding_with(&code, 704, CodeEffort::Exact);
    assert!(matches!(enc, PrefixCodeEncoding::Complex(_)));
    assert!(enc.bits() < simple_bits, "{}", enc.bits());
    // With a tiny alphabet the simple form wins, and a tie goes to it as well.
    let tiny = PrefixCode::Lengths(vec![1, 2, 3, 3]);
    let enc = choose_encoding_with(&tiny, 4, CodeEffort::Exact);
    assert!(matches!(enc, PrefixCodeEncoding::Simple { .. }));
}

#[test]
fn code_cost_is_the_chosen_encoding_size() {
    assert_eq!(encoded_code_cost(&PrefixCode::Single(200), 256), 12);
    let flat = PrefixCode::Lengths(vec![8; 256]);
    let cost = encoded_code_cost(&flat, 256);
    assert_eq!(cost, choose_encoding(&flat, 256).bits());
    assert!(cost > 12 && cost < 60, "{cost}");
    let mut pair = vec![0u8; 26];
    pair[3] = 1;
    pair[20] = 1;
    assert_eq!(encoded_code_cost(&PrefixCode::Lengths(pair), 26), 4 + 2 * 5);
}

#[test]
fn tokenize_pins_every_flag_combination() {
    let l = [3u8, 3, 3, 3, 0, 0, 0, 0, 0, 5];
    assert_eq!(tokenize(&l, true, true), [(3, 0), (16, 0), (17, 2), (5, 0)]);
    assert_eq!(
        tokenize(&l, false, false),
        [
            (3, 0),
            (3, 0),
            (3, 0),
            (3, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (5, 0)
        ]
    );
    assert_eq!(
        tokenize(&l, true, false),
        [
            (3, 0),
            (16, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (5, 0)
        ]
    );
    assert_eq!(
        tokenize(&l, false, true),
        [(3, 0), (3, 0), (3, 0), (3, 0), (17, 2), (5, 0)]
    );
}

#[test]
fn runs_of_exactly_three_use_a_repeat_code() {
    // The previous length starts at 8, so three eights are one code 16.
    assert_eq!(tokenize(&[8, 8, 8], true, false), [(16, 0)]);
    assert_eq!(tokenize(&[8, 8], true, false), [(8, 0), (8, 0)]);
    assert_eq!(tokenize(&[0, 0, 0, 1], false, true), [(17, 0), (1, 0)]);
    assert_eq!(tokenize(&[0, 0, 1], false, true), [(0, 0), (0, 0), (1, 0)]);
    // A run of seven repeats and a run of eleven zeros are split into literal plus chain.
    assert_eq!(tokenize(&[8; 7], true, false), [(8, 0), (16, 3)]);
    assert_eq!(
        tokenize(&[vec![0u8; 11], vec![1]].concat(), false, true),
        [(0, 0), (17, 7), (1, 0)]
    );
}

#[test]
fn complex_header_skips_unused_leading_code_length_symbols() {
    // Code length code order is 1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, ...
    let none_of_first_three = complex(Vec::from([(8, 0), (8, 0)]));
    assert_eq!(none_of_first_three.hskip, 3);
    let third_used = complex(Vec::from([(3, 0), (3, 0), (5, 0)]));
    assert_eq!(third_used.hskip, 2);
    let first_used = complex(Vec::from([(1, 0), (3, 0), (3, 0), (2, 0)]));
    assert_eq!(first_used.hskip, 0);
    let second_used = complex(Vec::from([(2, 0), (3, 0), (3, 0), (4, 0)]));
    assert_eq!(second_used.hskip, 0);
    let skip_two = complex(Vec::from([(3, 0), (4, 0), (4, 0), (5, 0)]));
    assert_eq!(skip_two.hskip, 2);
}
