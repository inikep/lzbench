// SPDX-License-Identifier: MIT
//! Tests of the cost model.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::float_cmp
)]

use super::*;

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

/// The first outputs of `SplitMix64` for seed 0 are the published test
/// vectors; the others were computed with an independent implementation
/// of the definition (Python integers masked to 64 bits).
#[test]
fn splitmix_matches_the_definition() {
    assert_eq!(splitmix(0), (0x9e37_79b9_7f4a_7c15, 0xe220_a839_7b1d_cdaf));
    assert_eq!(
        splitmix(0x9e37_79b9_7f4a_7c15),
        (0x3c6e_f372_fe94_f82a, 0x6e78_9e6a_a1b9_65f4)
    );
    assert_eq!(splitmix(1), (0x9e37_79b9_7f4a_7c16, 0x910a_2dec_8902_5cc1));
    assert_eq!(
        splitmix(u64::MAX),
        (0x9e37_79b9_7f4a_7c14, 0xe4d9_7177_1b65_2c20)
    );
    assert_eq!(
        splitmix(0x1234_5678_9abc_def0),
        (0xb06b_d032_1a07_5b05, 0x1619_22c6_45ce_50e8)
    );
}

/// Worked costs: counts `[4, 2, 1, 1, 0]` have total 8, so Shannon gives
/// `log2(8/4) = 1`, `2`, `3`, `3`, and the unused symbol costs
/// `log2(8 + 1) + penalty`.
#[test]
fn symbol_costs_by_mode() {
    let hist = [4, 2, 1, 1, 0];
    let missing = 9f64.log2() + 2.0;
    for mode in [
        CostMode::Shannon,
        CostMode::ShannonFloor,
        CostMode::CodeLengths,
    ] {
        let costs = symbol_costs(&hist, mode, 2.0).unwrap();
        for (c, want) in costs.iter().zip([1.0, 2.0, 3.0, 3.0, missing]) {
            near(*c, want);
        }
    }
    // The penalty is added as is.
    near(
        symbol_costs(&hist, CostMode::Shannon, 0.0).unwrap()[4],
        9f64.log2(),
    );
    near(
        symbol_costs(&hist, CostMode::Shannon, 5.0).unwrap()[4],
        9f64.log2() + 5.0,
    );
    // No counts: every symbol costs log2 of the alphabet size.
    let empty = symbol_costs(&[0, 0, 0, 0], CostMode::Shannon, 2.0).unwrap();
    assert_eq!(empty, vec![2.0; 4]);
    // Counts `[7, 1]`: Shannon gives log2(8/7) and 3; the floor lifts the
    // first to one bit because two symbols are used.
    let shannon = symbol_costs(&[7, 1], CostMode::Shannon, 2.0).unwrap();
    near(shannon[0], (8.0f64 / 7.0).log2());
    near(shannon[1], 3.0);
    let floor = symbol_costs(&[7, 1], CostMode::ShannonFloor, 2.0).unwrap();
    near(floor[0], 1.0);
    near(floor[1], 3.0);
    // A single used symbol costs nothing under every mode (no floor).
    for mode in [CostMode::Shannon, CostMode::ShannonFloor] {
        let one = symbol_costs(&[5, 0], mode, 2.0).unwrap();
        near(one[0], 0.0);
        near(one[1], 6f64.log2() + 2.0);
    }
    // Code lengths replace the entropy: counts `[5, 1, 1]` get lengths 1, 2, 2
    // (entropy would say 0.485, 2.46, 2.46).
    let lens = symbol_costs(&[5, 1, 1], CostMode::CodeLengths, 2.0).unwrap();
    assert_eq!(lens, vec![1.0, 2.0, 2.0]);
}

/// Cost of symbol `s` is `s`, so a cell's cost is its command symbol plus
/// the insert and copy extra bits. Symbols (RFC 7932, section 5): 0..=127
/// have an implicit distance (insert codes 0..=7, copy codes 0..=15, as
/// `base + (ins % 8) * 8 + copy % 8`, base 0 for copy 0..=7 and 64 for
/// 8..=15); 128..=191 and 192..=255 are the same cells explicit; 256 and
/// 320 are insert codes 8..=15 with copy 0..=7 and 8..=15; 640 is insert
/// 16..=23 with copy 16..=23. Extra bits: insert code 1 has 0, 9 has 2,
/// 17 has 7; copy code 3 has 0, 8 has 1, 20 has 8.
#[test]
fn command_tables_pin_cells() {
    let costs: Vec<f64> = (0..704).map(f64::from).collect();
    let (explicit, implicit, fin) = command_tables(&costs);
    assert_eq!((explicit.len(), implicit.len(), fin.len()), (576, 576, 24));
    let at = |ins: usize, cc: usize| ins * 24 + cc;
    near(explicit[at(0, 0)], 128.0);
    near(implicit[at(0, 0)], 0.0);
    near(explicit[at(1, 2)], 128.0 + 8.0 + 2.0);
    // Insert code 9, copy code 3: symbol 256 + 1 * 8 + 3, 2 extra bits.
    near(explicit[at(9, 3)], 267.0 + 2.0);
    // Insert 9, copy 8: symbol 320 + 8 + 0, extra 2 + 1.
    near(explicit[at(9, 8)], 328.0 + 3.0);
    // Insert 2, copy 9, implicit: symbol 64 + 2 * 8 + 1, extra 0 + 1.
    near(implicit[at(2, 9)], 81.0 + 1.0);
    // Insert 17, copy 20: symbol 640 + 1 * 8 + 4, extra 7 + 8.
    near(explicit[at(17, 20)], 652.0 + 15.0);
    // Insert codes of 8 and up have no implicit distance form.
    assert!(implicit[at(9, 3)].is_infinite());
    // Final commands use only copy codes without extra bits (0..=7) and
    // the cheaper of explicit and implicit, plus the insert extra bits:
    // insert 0 is symbol 0 (implicit, copy 0); insert 9 only explicit,
    // symbol 256 + 8 + 0 = 264, plus 2.
    near(fin[0], 0.0);
    near(fin[9], 264.0 + 2.0);
    // Insert 1: implicit symbol 8 (copy 0), no extra bits.
    near(fin[1], 8.0);
}

fn literal_only(bytes: &[u8], dist_map: Vec<u8>) -> CompressedMetaBlock {
    use krapfli::ir::{BlockSplit, Command, DistSymbol};
    CompressedMetaBlock {
        commands: vec![Command {
            insert_len: u32::try_from(bytes.len()).unwrap(),
            copy_len: 0,
            distance: 0,
            dist_symbol: DistSymbol::Implicit,
        }],
        literals: bytes.to_vec(),
        distance_params: DistanceParams::default(),
        literal_split: BlockSplit::single(u32::try_from(bytes.len()).unwrap()),
        command_split: BlockSplit::single(1),
        distance_split: BlockSplit::single(0),
        context_modes: vec![ContextMode::Utf8],
        literal_context_map: vec![0; 64],
        distance_context_map: dist_map,
        codes: None,
    }
}

const OPTS: ModelOptions = ModelOptions {
    mode: CostMode::Shannon,
    missing_penalty: 2.0,
    perturb: None,
};

/// A meta-block of one insert-only command with 12 literals has one used
/// command symbol, so it costs `log2(1/1) = 0` and every unused symbol
/// `log2(2) + 2 = 3`. Insert code 8 (10..=13) has 2 extra bits.
#[test]
fn final_command_and_distance_tree_of_a_small_model() {
    let data = b"abcdefghijkl";
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    let mb = literal_only(data, vec![0, 1, 1, 0]);
    let model = CostModel::build(&mb, &env, OPTS).unwrap();
    near(model.final_command(0, 8), 2.0);
    near(model.final_command(0, 0), 3.0);
    near(model.final_command(0, 1), 3.0 + 0.0);
    near(model.final_command(0, 9), 3.0 + 2.0);
    assert!(model.final_command(1, 8).is_infinite());
    assert_eq!(model.dist_tree(0, 0), 0);
    assert_eq!(model.dist_tree(0, 1), 1);
    assert_eq!(model.dist_tree(0, 2), 1);
    assert_eq!(model.dist_tree(0, 3), 0);
    assert_eq!(model.dist_tree(1, 0), 0);
}

/// An anchor before the stored range starts the sums at `base`; an
/// anchor at the start of the range ignores `base`.
#[test]
fn literal_prefix_anchors() {
    let data = b"the parse of the literal prefix, with an anchor.";
    let env = MetaBlockEnv {
        data,
        start: 0,
        window_bits: 16,
    };
    let mb = literal_only(data, vec![0; 4]);
    let model = CostModel::build(&mb, &env, OPTS).unwrap();
    let lay = Layout::of(&mb, &env).unwrap();
    let n = data.len();
    let full = LiteralPrefix::new(&model, &lay, &env, (0, n)).unwrap();
    let whole = full.literals(0, n);
    assert!(whole.is_finite() && whole > 0.0);
    let base = full.literals(0, 10);
    let anchored = |root, base| {
        let span = PrefixSpan {
            root,
            lo: 10,
            hi: n,
            base,
        };
        LiteralPrefix::anchored(&model, &lay, &env, span).unwrap()
    };
    let behind = anchored(0, base);
    near(behind.literals(0, n), whole);
    near(behind.literals(10, n), full.literals(10, n));
    near(behind.literals(12, 20), full.literals(12, 20));
    // From a position before the anchor the sum is infinite.
    assert!(behind.literals(5, n).is_infinite());
    let level = anchored(10, 123.0);
    near(level.literals(10, n), full.literals(10, n));
    near(level.literals(12, 20), full.literals(12, 20));
    assert!(
        LiteralPrefix::anchored(
            &model,
            &lay,
            &env,
            PrefixSpan {
                root: 11,
                lo: 10,
                hi: n,
                base: 0.0
            }
        )
        .is_err()
    );
}

#[test]
fn perturbation_is_seeded_and_bounded() {
    let base = vec![vec![1.0, 2.0, f64::INFINITY, 8.0]; 3];
    let run = |seed: u64| {
        let mut t = base.clone();
        let mut state = seed;
        perturb_costs(&mut t, &mut state, 0.25);
        t
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7), run(8));
    let out = run(7);
    let pairs = out.iter().flatten().zip(base.iter().flatten());
    for (&c, &o) in pairs {
        let bounded = c >= o * 0.75 && c <= o * 1.25;
        assert!(bounded || (o.is_infinite() && c.is_infinite()));
    }
}
