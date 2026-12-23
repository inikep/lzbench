// SPDX-License-Identifier: MIT
//! Exact results of the parser on small generated inputs.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#![allow(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    clippy::indexing_slicing
)]

use super::*;

/// FNV-1a of the commands, literals, and splits of a meta-block.
fn digest(mb: &CompressedMetaBlock) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut put = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for c in &mb.commands {
        put(u64::from(c.insert_len));
        put(u64::from(c.copy_len));
        put(u64::from(c.distance));
        put(match c.dist_symbol {
            DistSymbol::Implicit => 0,
            DistSymbol::Explicit => 1,
            DistSymbol::Cache(k) => 2 + u64::from(k),
        });
    }
    for &b in &mb.literals {
        put(u64::from(b));
    }
    for l in [&mb.literal_split, &mb.command_split, &mb.distance_split] {
        for (&t, &n) in l.types.iter().zip(&l.lengths) {
            put(u64::from(t) << 32 | u64::from(n));
        }
    }
    h
}

/// Three small deterministic inputs: text-like, repetitive, and mixed.
fn pin_inputs() -> Vec<(&'static str, Vec<u8>)> {
    let repetitive: Vec<u8> = b"abcabcabd-the-quick-brown-fox-0123456789\n"
        .iter()
        .copied()
        .cycle()
        .take(3000)
        .collect();
    let mut mixed = text(1200, 21);
    mixed.extend(noise(500, 3));
    mixed.extend_from_within(100..700);
    mixed.extend(text(700, 22));
    vec![
        ("text", text(3000, 7)),
        ("repetitive", repetitive),
        ("mixed", mixed),
    ]
}

type Tweak = fn(ParseConfig) -> ParseConfig;

/// Named parser settings spanning the tiers and every knob (`n` is the length
/// of the meta-block, for a label memory of two labels per position).
fn pin_configs(n: usize) -> Vec<(String, ParseConfig)> {
    let at = |level| ParseConfig::from_effort(&Effort { level, seed: 0 });
    let mut out: Vec<(String, ParseConfig)> = [0, 1, 2, 10, 11, 100, 101]
        .into_iter()
        .map(|l| (format!("level {l}"), at(l)))
        .collect();
    let base = at(2);
    let segments: [(&str, Tweak); 4] = [
        ("whole", |c| ParseConfig { segment: 0, ..c }),
        ("seg64", |c| ParseConfig { segment: 64, ..c }),
        ("seg257", |c| ParseConfig { segment: 257, ..c }),
        ("seg1", |c| ParseConfig {
            segment: 1,
            iterations: 1,
            ..c
        }),
    ];
    let knobs: [(&str, Tweak); 12] = [
        ("one label", |c| ParseConfig {
            label_memory: 1,
            ..c
        }),
        ("perturb 3", |c| ParseConfig {
            perturb: Some((3, 0.3)),
            ..c
        }),
        ("perturb 99", |c| ParseConfig {
            perturb: Some((99, 0.6)),
            iterations: 3,
            ..c
        }),
        ("perturb kick", |c| ParseConfig {
            perturb: Some((5, 0.0)),
            cost_mode: CostMode::CodeLengths,
            ..c
        }),
        ("code lengths", |c| ParseConfig {
            cost_mode: CostMode::CodeLengths,
            ..c
        }),
        ("floor", |c| ParseConfig {
            cost_mode: CostMode::ShannonFloor,
            iterations: 3,
            ..c
        }),
        ("penalty 0", |c| ParseConfig {
            missing_penalty: 0.0,
            ..c
        }),
        ("penalty 7", |c| ParseConfig {
            missing_penalty: 7.0,
            ..c
        }),
        ("short caps", |c| ParseConfig {
            length_cap: 4,
            skip_len: 8,
            ..c
        }),
        ("skip 20", |c| ParseConfig { skip_len: 20, ..c }),
        ("one start", |c| ParseConfig {
            starts: 1,
            labels: 1,
            iterations: 1,
            ..c
        }),
        ("iterations 4", |c| ParseConfig { iterations: 4, ..c }),
    ];
    let named = |(name, tweak): (&str, Tweak)| (name.to_string(), tweak(base));
    out.extend(segments.into_iter().map(named));
    // Memory for two labels per position of a whole-block segment.
    let two = ParseConfig {
        segment: 0,
        label_memory: 2 * (n + 1) * LABEL_BYTES,
        ..base
    };
    out.push(("two labels".to_string(), two));
    out.extend(knobs.into_iter().map(named));
    out
}

/// Pins of the parser's result: the exact bits after, and a digest of the
/// parse, for each input and setting. These are pins, not derivations: they
/// were produced by running this code once. A change of the parser or its
/// cost model that picks other parses must update them deliberately (and,
/// for the command line tool, bump `OUTPUT_EPOCH` in
/// `crates/krapfli-cli/src/version.rs`). A pin that moves without such a
/// change is a regression.
#[test]
fn parse_results_are_pinned() {
    let mut actual = Vec::new();
    for (name, data) in pin_inputs() {
        let (mb, window_bits) = reference_block(&data);
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits,
        };
        let len = meta_block_len(&mb, &env).unwrap();
        assert_eq!(len, data.len());
        let table = build_match_table(&env, len, Config::practical()).unwrap();
        for (label, cfg) in pin_configs(len) {
            let (out, outcome) = reparsed(&mb, &env, &cfg, MatchSource::Table(&table));
            let before = meta_block_cost(
                &mb,
                &env,
                &SerializeOptions {
                    keep_codes: false,
                    ..SerializeOptions::default()
                },
            )
            .unwrap()
            .total();
            assert_eq!(outcome.bits_before, before);
            let after = meta_block_cost(
                &out,
                &env,
                &SerializeOptions {
                    keep_codes: false,
                    ..SerializeOptions::default()
                },
            )
            .unwrap()
            .total();
            assert_eq!(outcome.bits_after, after);
            if cfg.perturb.is_none() {
                assert!(after <= before);
            }
            if after == before && cfg.perturb.is_none() {
                assert_eq!(
                    out, mb,
                    "{name} {label}: no gain must leave the block alone"
                );
            }
            actual.push(format!(
                "(\"{name}\", \"{label}\", {before}, {after}, {:#x}),",
                digest(&out)
            ));
        }
    }
    let want: Vec<&str> = PARSE_PINS.to_vec();
    assert!(
        actual.join("\n") == want.join("\n"),
        "actual pins:\n{}",
        actual.join("\n")
    );
}

const PARSE_PINS: &[&str] = &[
    "(\"text\", \"level 0\", 5405, 5189, 0xadfc8a8c47ed4bee),",
    "(\"text\", \"level 1\", 5405, 5185, 0xcb0f362fb61982a0),",
    "(\"text\", \"level 2\", 5405, 5159, 0xc5ecbc1960cad053),",
    "(\"text\", \"level 10\", 5405, 5159, 0xc5ecbc1960cad053),",
    "(\"text\", \"level 11\", 5405, 5159, 0xc5ecbc1960cad053),",
    "(\"text\", \"level 100\", 5405, 5159, 0xc5ecbc1960cad053),",
    "(\"text\", \"level 101\", 5405, 5158, 0xb8cc8555c8d76972),",
    "(\"text\", \"whole\", 5405, 5159, 0xc5ecbc1960cad053),",
    "(\"text\", \"seg64\", 5405, 5162, 0x115a16c86f34d73a),",
    "(\"text\", \"seg257\", 5405, 5160, 0xbf24a13c9c3b95be),",
    "(\"text\", \"seg1\", 5405, 5405, 0x991b71490b6c8fc7),",
    "(\"text\", \"two labels\", 5405, 5157, 0xa9e0d1e2f31a739),",
    "(\"text\", \"one label\", 5405, 5172, 0xd4f35d536ae74957),",
    "(\"text\", \"perturb 3\", 5405, 5200, 0xa2f3c5f75f85b50a),",
    "(\"text\", \"perturb 99\", 5405, 5166, 0xe19b1443cd0a741b),",
    "(\"text\", \"perturb kick\", 5405, 5158, 0x14d9388004fb8252),",
    "(\"text\", \"code lengths\", 5405, 5158, 0x14d9388004fb8252),",
    "(\"text\", \"floor\", 5405, 5158, 0xb8cc8555c8d76972),",
    "(\"text\", \"penalty 0\", 5405, 5163, 0x6bd325426eeb074),",
    "(\"text\", \"penalty 7\", 5405, 5159, 0xb8dff3f02410fc08),",
    "(\"text\", \"short caps\", 5405, 5405, 0x991b71490b6c8fc7),",
    "(\"text\", \"skip 20\", 5405, 5159, 0xc5ecbc1960cad053),",
    "(\"text\", \"one start\", 5405, 5203, 0x3964fcfccccbbe60),",
    "(\"text\", \"iterations 4\", 5405, 5158, 0xb8cc8555c8d76972),",
    "(\"repetitive\", \"level 0\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"level 1\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"level 2\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"level 10\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"level 11\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"level 100\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"level 101\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"whole\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"seg64\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"seg257\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"seg1\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"two labels\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"one label\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"perturb 3\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"perturb 99\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"perturb kick\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"code lengths\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"floor\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"penalty 0\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"penalty 7\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"short caps\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"skip 20\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"one start\", 382, 382, 0xfdd9905ad136250c),",
    "(\"repetitive\", \"iterations 4\", 382, 382, 0xfdd9905ad136250c),",
    "(\"mixed\", \"level 0\", 8038, 7898, 0x27ea0b69bc0c31c),",
    "(\"mixed\", \"level 1\", 8038, 7928, 0xfe3fb97a1926655),",
    "(\"mixed\", \"level 2\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"level 10\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"level 11\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"level 100\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"level 101\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"whole\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"seg64\", 8038, 8038, 0x809530219f11ed0a),",
    "(\"mixed\", \"seg257\", 8038, 7976, 0x56c8e33e14d717cb),",
    "(\"mixed\", \"seg1\", 8038, 8038, 0x809530219f11ed0a),",
    "(\"mixed\", \"two labels\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"one label\", 8038, 7898, 0x27ea0b69bc0c31c),",
    "(\"mixed\", \"perturb 3\", 8038, 7925, 0xe44367b258587d26),",
    "(\"mixed\", \"perturb 99\", 8038, 7921, 0xb11568228fdb60ff),",
    "(\"mixed\", \"perturb kick\", 8038, 7902, 0x737b4fb2dab5b86d),",
    "(\"mixed\", \"code lengths\", 8038, 7902, 0x737b4fb2dab5b86d),",
    "(\"mixed\", \"floor\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"penalty 0\", 8038, 7916, 0xd29b8d9022c4efb0),",
    "(\"mixed\", \"penalty 7\", 8038, 7907, 0xaf4a56d20fe0c92d),",
    "(\"mixed\", \"short caps\", 8038, 8036, 0xdff5c100a547f834),",
    "(\"mixed\", \"skip 20\", 8038, 7923, 0xdb563174cd127942),",
    "(\"mixed\", \"one start\", 8038, 7898, 0x27ea0b69bc0c31c),",
    "(\"mixed\", \"iterations 4\", 8038, 7923, 0xdb563174cd127942),",
];

/// Mixed content of a few KB (with repeated and constant stretches when `extras`) on which a
/// later iteration of the parser, or another path of the program, can tie with the best one in
/// exact bits while being a different parse.
fn tie_input(k: u32, extras: bool) -> Vec<u8> {
    let u = (k % 4) + 1;
    let n = |count: u32| usize::try_from(count).unwrap();
    let mut data = text(n(800 + 300 * u), 31 + k);
    data.extend((0u32..60 * u).flat_map(|i| (i * (7 + u)).to_le_bytes()));
    data.extend(
        noise(n(200 * u), 5 + k)
            .into_iter()
            .map(|b| b'a' + b % u8::try_from(3 + u).unwrap()),
    );
    data.extend(text(n(300 * u), 32 + k));
    data.extend((0..400 * u).map(|i| ((i * i * (k + 1)) >> 3) as u8));
    if extras && k.is_multiple_of(3) {
        data.extend_from_within(..1500);
    }
    if extras && k.is_multiple_of(5) {
        data.extend(core::iter::repeat_n(b'x', 300));
        data.extend(b"abababababab".repeat(40));
    }
    data
}

/// Cases where one choice among equally cheap parses decides the result (the first one found
/// must win in each): `(name, input, extras, level, segment, iterations)`. The first two are a
/// later iteration tying with an earlier one; then the end of the last segment and the end of
/// an inner segment. Pins (see `parse_results_are_pinned`).
#[test]
fn ties_keep_the_first_parse_found() {
    let cases: [(&str, u32, bool, u32, usize, u32); 4] = [
        ("iterations a", 7, false, 2, DEFAULT_SEGMENT, 5),
        ("iterations b", 15, false, 2, DEFAULT_SEGMENT, 5),
        ("finish", 15, true, 2, 300, 2),
        ("commit", 0, true, 1, 97, 1),
    ];
    let mut actual = Vec::new();
    for (name, k, extras, level, segment, iterations) in cases {
        let data = tie_input(k, extras);
        let (mb, window_bits) = reference_block(&data);
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits,
        };
        let len = meta_block_len(&mb, &env).unwrap();
        let table = build_match_table(&env, len, Config::practical()).unwrap();
        let cfg = ParseConfig {
            iterations,
            segment,
            ..ParseConfig::from_effort(&Effort { level, seed: 0 })
        };
        let (out, outcome) = reparsed(&mb, &env, &cfg, MatchSource::Table(&table));
        actual.push(format!(
            "(\"{name}\", {}, {}, {:#x}),",
            outcome.bits_before,
            outcome.bits_after,
            digest(&out)
        ));
    }
    assert!(
        actual.join("\n") == TIE_PINS.join("\n"),
        "actual pins:\n{}",
        actual.join("\n")
    );
}

const TIE_PINS: &[&str] = &[
    "(\"iterations a\", 12043, 10422, 0xc6d212d1e20555a3),",
    "(\"iterations b\", 11263, 9757, 0x1717cc2664a142c6),",
    "(\"finish\", 11376, 10173, 0xe3bf6252ad859f0c),",
    "(\"commit\", 8547, 8216, 0x992e43c0171e6e5c),",
];
