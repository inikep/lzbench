#![allow(
// SPDX-License-Identifier: MIT
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
use super::*;
use krapfli::Limits;

#[test]
fn covering_window() {
    assert_eq!(covering_lgwin(0), 10);
    assert_eq!(covering_lgwin(1008), 10);
    assert_eq!(covering_lgwin(1009), 11);
    assert_eq!(covering_lgwin(usize::MAX), 24);
}

#[test]
fn builtin_streams_round_trip() {
    for data in [&b""[..], b"x", b"hello hello hello", &[0u8; 5000][..]] {
        let bytes = produce(&SeedKind::Builtin { lgwin: 16 }, data, None).unwrap();
        let limits = Limits {
            max_output_bytes: data.len(),
            max_memory_bytes: Limits::DEFAULT_MAX_MEMORY,
        };
        assert_eq!(krapfli::decode(&bytes, &limits).unwrap(), data);
    }
}

#[test]
fn plans_grow_with_effort_and_start_with_baseline() {
    let small = plan(5000, 1, 24, None);
    let mid = plan(5000, 10, 24, None);
    let high = plan(5000, 100, 24, None);
    let max = plan(5000, 1000, 24, None);
    assert_ne!(small.len(), 0);
    assert!(mid.len() >= small.len() && high.len() >= mid.len() && max.len() >= high.len());
    assert_eq!(small.first(), mid.first());
    #[cfg(feature = "seed")]
    {
        assert_eq!(small.len(), 2);
        assert!(max.len() > 30);
        // 5000 bytes: stock window 13 with the size hint, then lgwin 22.
        match small.first().map(|s| (&s.kind, s.role)) {
            Some((SeedKind::Reference(p), Role::StockCli)) => {
                assert_eq!((p.quality, p.lgwin, p.lgblock), (11, 13, 0));
                assert_eq!(p.size_hint, Some(5000));
            }
            other => panic!("unexpected {other:?}"),
        }
        let fallback = &small[1];
        assert_eq!(fallback.role, Role::LibraryDefault);
        assert!(!fallback.optimize);
        assert!(mid[1].optimize);
        // From effort 6 on, one quality 10 basin seed with the stock window.
        let basins = |p: &[Seed]| {
            p.iter()
                .filter(|s| s.group == BASIN_GROUP)
                .map(|s| match &s.kind {
                    SeedKind::Reference(p) => (p.quality, p.lgwin),
                    _ => (0, 0),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(basins(&plan(5000, 5, 24, None)), []);
        assert_eq!(basins(&mid), [(10, 13)]);
        assert_eq!(basins(&high), [(10, 13)]);
    }
}

#[test]
fn no_duplicate_seeds_and_cap_is_respected() {
    let seeds = plan(100, 1000, 16, None);
    for (i, a) in seeds.iter().enumerate() {
        assert!(seeds.iter().skip(i + 1).all(|b| a.kind != b.kind));
    }
    #[cfg(feature = "seed")]
    for s in &seeds {
        if let SeedKind::Reference(p) = &s.kind {
            assert!(p.lgwin <= 16);
        }
    }
}

#[test]
fn original_seed_requires_window_within_cap() {
    assert_eq!(
        plan(10, 1, 24, Some(22)).first().map(|s| &s.kind),
        Some(&SeedKind::Original)
    );
    assert_ne!(
        plan(10, 1, 16, Some(22)).first().map(|s| &s.kind),
        Some(&SeedKind::Original)
    );
}
#[test]
fn original_seed_is_copied_or_reported_missing() {
    assert_eq!(
        produce(&SeedKind::Original, b"data", Some(b"orig")).unwrap(),
        b"orig"
    );
    assert_eq!(
        produce(&SeedKind::Original, b"data", None).unwrap_err(),
        "no original stream"
    );
}

#[test]
fn window_of_each_seed_kind() {
    assert_eq!(SeedKind::Original.lgwin(), None);
    assert_eq!(SeedKind::Builtin { lgwin: 18 }.lgwin(), Some(18));
}

#[cfg(feature = "seed")]
#[test]
fn reference_seed_reports_encoder_errors_without_input_bytes() {
    let bad = seed_encoder::Params {
        quality: 12,
        ..seed_encoder::Params::default()
    };
    let err = produce(&SeedKind::Reference(Box::new(bad)), b"secret", None).unwrap_err();
    // krapfli-seed accepts qualities 10 and 11 only; the C encoder 0 to 11.
    let range = if cfg!(feature = "cref") {
        "0..=11"
    } else {
        "10..=11"
    };
    assert_eq!(
        err,
        format!("reference encoder: quality 12 is outside {range}")
    );
    let good = seed_encoder::Params::new(10, 16).unwrap();
    let out = produce(&SeedKind::Reference(Box::new(good.clone())), b"abc", None).unwrap();
    assert_eq!(out, seed_encoder::compress(b"abc", &good).unwrap());
    assert_eq!(SeedKind::Reference(Box::new(good)).lgwin(), Some(16));
}

#[test]
fn the_builtin_stream_is_one_meta_block_per_16_mib_of_input() {
    let stream = builtin_stream(b"hello world", 16);
    assert_eq!(stream.meta_blocks.len(), 1);
    assert_eq!(stream.window_bits, 16);
    assert!(builtin_stream(b"", 16).meta_blocks.len() <= 1);
    assert_eq!(builtin_stream(b"x", 9).window_bits, MIN_LGWIN);
    assert_eq!(builtin_stream(b"x", 30).window_bits, MAX_LGWIN);
}

#[test]
fn the_stock_size_hint_is_the_input_size_capped_at_a_gibibyte() {
    assert_eq!(stock_size_hint(0), None);
    assert_eq!(stock_size_hint(1), Some(1));
    assert_eq!(stock_size_hint(5000), Some(5000));
    assert_eq!(stock_size_hint(1 << 30), Some(1 << 30));
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(stock_size_hint((1 << 30) + 1), Some(1 << 30));
        assert_eq!(stock_size_hint(1 << 40), Some(1 << 30));
    }
}

#[cfg(feature = "seed")]
fn ref_params(quality: u8, lgwin: u8, hint: Option<u64>) -> SeedKind {
    SeedKind::Reference(Box::new(seed_encoder::Params {
        quality,
        lgwin,
        size_hint: hint,
        ..seed_encoder::Params::default()
    }))
}

#[cfg(feature = "seed")]
#[test]
fn the_size_hint_only_matters_below_quality_10() {
    // Same stream at quality 10 and 11, whatever the hint.
    assert!(same_output(
        &ref_params(11, 22, Some(5)),
        &ref_params(11, 22, None)
    ));
    assert!(same_output(
        &ref_params(10, 22, Some(5)),
        &ref_params(10, 22, Some(9))
    ));
    // Other parameters, and the quality itself, still distinguish seeds.
    assert!(!same_output(
        &ref_params(11, 22, None),
        &ref_params(11, 23, None)
    ));
    assert!(!same_output(
        &ref_params(11, 22, None),
        &ref_params(10, 22, None)
    ));
    // A hint can change a lower-quality stream.
    assert!(!same_output(
        &ref_params(9, 22, Some(5)),
        &ref_params(9, 22, None)
    ));
    assert!(same_output(
        &ref_params(9, 22, Some(5)),
        &ref_params(9, 22, Some(5))
    ));
    assert!(!same_output(
        &SeedKind::Builtin { lgwin: 16 },
        &SeedKind::Builtin { lgwin: 17 }
    ));
    assert!(same_output(&SeedKind::Original, &SeedKind::Original));
}

#[cfg(feature = "seed")]
#[test]
fn a_library_default_that_repeats_the_stock_stream_is_not_added() {
    // 3,000,000 bytes: the stock window is 22, so the stock seed (with its
    // size hint) and the library default (no hint) are the same stream.
    assert_eq!(covering_lgwin(3_000_000), 22);
    let seeds = plan(3_000_000, 1, 24, None);
    assert_eq!(seeds.len(), 1);
    assert_eq!(seeds[0].role, Role::StockCli);
    // With a different stock window both stay.
    assert_eq!(plan(5000, 1, 24, None).len(), 2);
}

#[cfg(feature = "seed")]
fn reference_labels(seeds: &[Seed]) -> Vec<&str> {
    seeds.iter().map(|s| s.label.as_str()).collect()
}

#[cfg(feature = "seed")]
#[test]
fn the_seed_matrix_of_each_effort_preset_is_documented_by_its_labels() {
    let labels = |effort| reference_labels(&plan(5000, effort, 24, None)).join("|");
    assert_eq!(
        labels(1),
        "stock cli q11 lgwin13|library default q11 lgwin22"
    );
    assert_eq!(
        labels(2),
        "stock cli q11 lgwin13|library default q11 lgwin22|ref q11 lgwin24 generic lgblock0"
    );
    assert_eq!(
        labels(10),
        "stock cli q11 lgwin13|library default q11 lgwin22|ref q10 lgwin13|ref q11 lgwin24 generic lgblock0"
    );
    let tier100 = [
        "stock cli q11 lgwin13",
        "library default q11 lgwin22",
        "ref q10 lgwin13",
        "ref q11 lgwin24 generic lgblock0",
        "ref q11 lgwin22 text lgblock0",
        "ref q11 lgwin22 font lgblock0",
        "ref q11 lgwin13 text lgblock0",
        "ref q11 lgwin13 font lgblock0",
        "ref q11 lgwin24 text lgblock0",
        "ref q11 lgwin24 font lgblock0",
        "ref q11 lgwin22 generic lgblock16",
        "ref q11 lgwin22 generic lgblock18",
        "ref q11 lgwin22 generic lgblock20",
        "ref q11 lgwin22 generic lgblock22",
        "ref q11 lgwin22 generic lgblock24",
    ]
    .join("|");
    assert_eq!(labels(100), tier100);
    // The seed matrix at effort 1000 adds every window from 16 and the
    // block sizes of the three main windows.
    let all = plan(5000, 1000, 24, None);
    assert!(
        reference_labels(&all).contains(&"ref q11 lgwin16 font lgblock0"),
        "{:?}",
        reference_labels(&all)
    );
    assert!(reference_labels(&all).contains(&"ref q11 lgwin13 text lgblock24"));
    assert!(reference_labels(&all).contains(&"ref q11 lgwin24 generic lgblock20"));
}

#[cfg(feature = "seed")]
#[test]
fn reference_seeds_carry_the_quality_block_size_and_mode_of_their_label() {
    let seeds = plan(5000, 1000, 24, None);
    for seed in &seeds {
        let SeedKind::Reference(p) = &seed.kind else {
            panic!("not a reference seed: {}", seed.label);
        };
        let expected_quality = if seed.group == BASIN_GROUP { 10 } else { 11 };
        assert_eq!(p.quality, expected_quality, "{}", seed.label);
        let mode = match p.mode {
            seed_encoder::Mode::Generic => "generic",
            seed_encoder::Mode::Text => "text",
            seed_encoder::Mode::Font => "font",
        };
        if seed.role == Role::Extra && seed.group != BASIN_GROUP {
            let want = format!("ref q11 lgwin{} {mode} lgblock{}", p.lgwin, p.lgblock);
            assert_eq!(seed.label, want);
        }
        assert_eq!(p.size_hint.is_some(), seed.role == Role::StockCli);
    }
    let blocks: Vec<u8> = seeds
        .iter()
        .filter_map(|s| match &s.kind {
            SeedKind::Reference(p) if p.lgblock != 0 => Some(p.lgblock),
            _ => None,
        })
        .collect();
    assert!(blocks.iter().all(|b| [16, 18, 20, 22, 24].contains(b)));
    assert!(blocks.len() >= 5);
    // Effort 100 and effort 1000 share their first 100-tier seeds.
    let at100 = plan(5000, 100, 24, None);
    assert!(
        at100
            .iter()
            .all(|s| seeds.iter().any(|t| t.kind == s.kind && t.group == s.group))
    );
}

#[cfg(feature = "seed")]
#[test]
fn only_seeds_that_differ_from_stock_in_the_window_are_derivable() {
    let derive_of = |effort| {
        plan(5000, effort, 24, None)
            .into_iter()
            .map(|s| (s.label, s.derive))
            .collect::<Vec<_>>()
    };
    // Effort 1: the library default window is derived or skipped, never encoded.
    assert_eq!(
        derive_of(1),
        [
            ("stock cli q11 lgwin13".to_string(), Derive::Never),
            (
                "library default q11 lgwin22".to_string(),
                Derive::Window { encode: false }
            ),
        ]
    );
    let at100 = derive_of(100);
    let derive = |label: &str| {
        at100
            .iter()
            .find(|(l, _)| l == label)
            .map(|(_, d)| *d)
            .unwrap()
    };
    assert_eq!(
        derive("library default q11 lgwin22"),
        Derive::Window { encode: true }
    );
    assert_eq!(
        derive("ref q11 lgwin24 generic lgblock0"),
        Derive::Window { encode: true }
    );
    // Another mode, block size, or quality needs the encoder.
    assert_eq!(derive("ref q11 lgwin22 text lgblock0"), Derive::Never);
    assert_eq!(derive("ref q11 lgwin22 generic lgblock16"), Derive::Never);
    assert_eq!(derive("ref q10 lgwin13"), Derive::Never);
    // A window below the stock one is not derivable either.
    let small = plan(5000, 1000, 24, None);
    let lower = small
        .iter()
        .find(|s| s.label == "ref q11 lgwin16 generic lgblock0")
        .unwrap();
    assert_eq!(lower.derive, Derive::Window { encode: true });
    let below = plan(100_000, 1000, 24, None);
    let lower = below
        .iter()
        .find(|s| s.label == "ref q11 lgwin16 generic lgblock0")
        .unwrap();
    assert_eq!(covering_lgwin(100_000), 17);
    assert_eq!(lower.derive, Derive::Never);
}

#[cfg(feature = "seed")]
#[test]
fn seed_groups_and_optimize_flags_follow_the_effort() {
    let seeds = plan(5000, 1000, 24, None);
    let find = |label: &str| seeds.iter().find(|s| s.label == label).unwrap();
    assert_eq!(
        (
            find("stock cli q11 lgwin13").group,
            find("stock cli q11 lgwin13").optimize
        ),
        (1, true)
    );
    assert_eq!(find("library default q11 lgwin22").group, 5);
    assert!(find("library default q11 lgwin22").optimize);
    assert_eq!(find("ref q11 lgwin24 generic lgblock0").group, 5);
    assert_eq!(find("ref q10 lgwin13").group, BASIN_GROUP);
    assert_eq!(find("ref q11 lgwin22 text lgblock0").group, 100);
    assert_eq!(find("ref q11 lgwin16 text lgblock0").group, 1000);
    assert!(seeds.iter().skip(1).all(|s| s.optimize));
}

#[cfg(not(feature = "seed"))]
#[test]
fn builtin_plans_list_the_stock_default_and_largest_windows() {
    let at = |effort| {
        plan(5000, effort, 24, None)
            .into_iter()
            .map(|s| (s.label, s.role, s.optimize, s.group))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        at(1),
        [
            ("builtin lgwin13".to_string(), Role::StockCli, true, 1),
            (
                "builtin lgwin22".to_string(),
                Role::LibraryDefault,
                false,
                5
            ),
        ]
    );
    // Seeds of group 5 are only optimized from effort 5 on.
    let group_5 = |optimize| {
        [
            ("builtin lgwin13".to_string(), Role::StockCli, true, 1),
            (
                "builtin lgwin22".to_string(),
                Role::LibraryDefault,
                optimize,
                5,
            ),
            ("builtin lgwin24".to_string(), Role::Extra, optimize, 5),
        ]
    };
    assert_eq!(at(2), group_5(false));
    assert_eq!(at(4), group_5(false));
    assert_eq!(at(5), group_5(true));
    assert_eq!(at(100), group_5(true));
    // The cap bounds every window, and a duplicate window is listed once.
    let capped = plan(5000, 2, 16, None);
    let labels: Vec<_> = capped.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(labels, ["builtin lgwin13", "builtin lgwin16"]);
    assert_eq!(capped[1].role, Role::LibraryDefault);
    // A cap below the smallest window raises to it.
    let tiny = plan(5000, 1, 4, None);
    assert!(
        tiny.iter()
            .all(|s| s.kind == SeedKind::Builtin { lgwin: MIN_LGWIN })
    );
    assert_eq!(tiny.len(), 1);
}
