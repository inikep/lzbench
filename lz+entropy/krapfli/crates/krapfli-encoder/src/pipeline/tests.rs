#![allow(
// SPDX-License-Identifier: MIT
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
use super::test_util::{config, fresh, manual_seed};
use super::*;
use crate::seeds::{self, SeedKind};

#[test]
fn expired_follows_deadline_and_cancel_flag_and_records_the_hit() {
    let plan = seeds::plan(10, 1, 24, None);
    // Neither a deadline nor a flag.
    let cfg = config(b"0123456789", &plan);
    let run = fresh(&cfg);
    assert!(!run.expired());
    assert!(!run.hit.load(Ordering::Relaxed));
    // A cleared flag does not expire the run; a set one does.
    let flag = Arc::new(AtomicBool::new(false));
    let mut cfg = config(b"0123456789", &plan);
    cfg.cancel = Some(Arc::clone(&flag));
    let run = fresh(&cfg);
    assert!(!run.expired());
    assert!(!run.hit.load(Ordering::Relaxed));
    flag.store(true, Ordering::Relaxed);
    assert!(run.expired());
    assert!(run.hit.load(Ordering::Relaxed));
    // A deadline in the past expires; one far away does not.
    let mut cfg = config(b"0123456789", &plan);
    cfg.deadline = Instant::now().checked_sub(Duration::from_secs(1));
    let run = fresh(&cfg);
    assert!(run.expired());
    assert!(run.hit.load(Ordering::Relaxed));
    let mut cfg = config(b"0123456789", &plan);
    cfg.deadline = Instant::now().checked_add(Duration::from_secs(3600));
    let run = fresh(&cfg);
    assert!(!run.expired());
    assert!(!run.hit.load(Ordering::Relaxed));
}

#[test]
fn verify_requires_the_exact_input() {
    let plan = seeds::plan(4, 1, 24, None);
    let cfg = config(b"abcd", &plan);
    let run = Run {
        cfg: &cfg,
        hit: AtomicBool::new(false),
        inner: AtomicU32::new(1),
        dict: None,
        tables: Arc::default(),
    };
    let good = krapfli::serialize(&seeds::builtin_stream(b"abcd", 16)).unwrap();
    assert_eq!(run.verify(&good), Ok(()));
    let other = krapfli::serialize(&seeds::builtin_stream(b"abce", 16)).unwrap();
    assert_eq!(
        run.verify(&other),
        Err("decoded bytes differ from the input".to_string())
    );
    let err = run.verify(&[0xFF, 0xFF, 0xFF]).unwrap_err();
    assert!(err.starts_with("does not decode: "), "{err}");
}

#[test]
fn a_cancelled_run_reports_the_time_limit_and_produces_nothing_unverified() {
    let data = b"hello hello hello hello".repeat(8);
    let plan = seeds::plan(data.len(), 1, 24, None);
    let mut cfg = config(&data, &plan);
    cfg.cancel = Some(Arc::new(AtomicBool::new(true)));
    // The baseline seed always runs, so a cancelled run still yields a verified stream.
    let result = run(&cfg).unwrap();
    assert!(result.time_limit_hit);
    assert_eq!(result.winner, 0);
    assert_eq!(result.reports[0].status, Status::Verified);
    let limits = Limits {
        max_output_bytes: data.len(),
        max_memory_bytes: Limits::DEFAULT_MAX_MEMORY,
    };
    assert_eq!(decode(&result.best, &limits).unwrap(), data);
}

#[test]
fn seeds_whose_stream_is_wrong_are_reported_and_the_next_seed_wins() {
    let data = b"abcdabcdabcdabcd";
    let wrong = krapfli::serialize(&seeds::builtin_stream(b"zzzz", 16)).unwrap();
    let list = [
        manual_seed(SeedKind::Original, Role::Original),
        manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra),
    ];
    let mut cfg = config(data, &list);
    cfg.original = Some(&wrong);
    let result = run(&cfg).unwrap();
    assert_eq!(result.winner, 1);
    assert_eq!(
        result.reports[0].status,
        Status::Failed("seed stream rejected: decoded bytes differ from the input".to_string())
    );
    assert_eq!(result.reports[1].status, Status::Verified);
    assert!(!result.time_limit_hit);

    cfg.original = Some(&[0xFF, 0xFF, 0xFF]);
    let result = run(&cfg).unwrap();
    assert!(
        matches!(
            &result.reports[0].status,
            Status::Failed(msg) if msg.starts_with("seed stream rejected: does not decode: ")
        ),
        "{:?}",
        result.reports[0].status
    );
    assert_eq!(result.winner, 1);
}

#[test]
fn no_verified_seed_is_an_error() {
    let list = [manual_seed(SeedKind::Original, Role::Original)];
    let cfg = config(b"abcd", &list);
    assert!(matches!(run(&cfg), Err(EncodeError::NoCandidate)));
}

fn slot_with(index: usize, raw: Option<Vec<u8>>, best: Option<Vec<u8>>) -> Slot {
    let seed = manual_seed(SeedKind::Original, Role::Extra);
    let mut slot = Slot::new(index, &seed);
    slot.raw = raw;
    slot.best = best;
    slot
}

#[test]
fn a_slot_keeps_only_strictly_smaller_streams() {
    let mut slot = slot_with(0, Some(vec![0; 10]), None);
    assert_eq!(slot.best_len(), Some(10));
    slot.offer(vec![1; 10]);
    slot.offer(vec![1; 11]);
    assert_eq!(slot.best, None);
    slot.offer(vec![2; 9]);
    assert_eq!(slot.best, Some(vec![2; 9]));
    slot.offer(vec![3; 9]);
    assert_eq!(slot.best, Some(vec![2; 9]));
    slot.offer(vec![4; 8]);
    assert_eq!(slot.best, Some(vec![4; 8]));
    assert_eq!(slot.best_len(), Some(8));
    // Without a seed stream the first offer is taken, whatever its size.
    let mut bare = slot_with(1, None, None);
    assert_eq!(bare.best_len(), None);
    bare.offer(vec![5; 50]);
    assert_eq!(bare.best, Some(vec![5; 50]));
}

#[test]
fn the_smallest_stream_wins_and_ties_go_to_the_earlier_seed() {
    let slots = vec![
        slot_with(0, Some(vec![0; 10]), None),
        slot_with(1, Some(vec![1; 8]), None),
        slot_with(2, Some(vec![2; 8]), None),
        slot_with(3, None, None),
    ];
    let result = finish(slots, false).unwrap();
    assert_eq!(result.winner, 1);
    assert_eq!(result.best, vec![1; 8]);
    assert!(!result.time_limit_hit);
    let sizes: Vec<_> = result.reports.iter().map(|r| r.best_bytes).collect();
    assert_eq!(sizes, [Some(10), Some(8), Some(8), None]);
    assert!(result.reports.iter().all(|r| !r.optimized));
    // An optimized stream beats an equally large raw one only by being earlier.
    let slots = vec![
        slot_with(0, Some(vec![0; 12]), None),
        slot_with(1, Some(vec![1; 12]), Some(vec![9; 7])),
        slot_with(2, Some(vec![2; 12]), Some(vec![8; 7])),
    ];
    let result = finish(slots, true).unwrap();
    assert_eq!((result.winner, result.best), (1, vec![9; 7]));
    assert!(result.time_limit_hit);
    let flags: Vec<_> = result.reports.iter().map(|r| r.optimized).collect();
    assert_eq!(flags, [false, true, true]);
    assert_eq!(result.reports[2].best_bytes, Some(7));
}

#[test]
fn no_stream_at_all_is_no_candidate() {
    assert!(matches!(
        finish(Vec::new(), false),
        Err(EncodeError::NoCandidate)
    ));
    let slots = vec![slot_with(0, None, None)];
    assert!(matches!(
        finish(slots, false),
        Err(EncodeError::NoCandidate)
    ));
}

#[test]
fn verification_limits_follow_the_input_and_the_memory_budget() {
    let plan = seeds::plan(4, 1, 24, None);
    let mut cfg = config(b"abcd", &plan);
    cfg.max_memory_bytes = 12_345;
    let run = fresh(&cfg);
    assert_eq!(
        run.limits(),
        Limits {
            max_output_bytes: 4,
            max_memory_bytes: 12_345
        }
    );
}

#[test]
fn optimizer_calls_get_the_run_settings() {
    let plan = seeds::plan(4, 1, 24, None);
    let flag = Arc::new(AtomicBool::new(false));
    let mut cfg = config(b"abcd", &plan);
    cfg.deadline = Instant::now().checked_add(Duration::from_secs(3600));
    cfg.cancel = Some(Arc::clone(&flag));
    cfg.optimizer_memory = Some(777_000);
    let run = fresh(&cfg);
    run.inner.store(3, Ordering::Relaxed);
    let options = run.optimizer_options();
    assert_eq!(options.deadline, cfg.deadline);
    assert!(options.cancel.is_some_and(|c| Arc::ptr_eq(&c, &flag)));
    assert_eq!(options.memory_bytes, Some(777_000));
    assert!(options.single_tier);
    assert!(options.dict.is_none());
    assert!(
        options
            .match_tables
            .is_some_and(|t| Arc::ptr_eq(&t, &run.tables))
    );
    assert_eq!(options.threads, 3);
}

#[test]
fn threads_are_shared_between_the_jobs_of_a_batch() {
    let plan = seeds::plan(4, 1, 24, None);
    let share = |threads: usize, jobs: usize| {
        let mut cfg = config(b"abcd", &plan);
        cfg.threads = threads;
        let run = fresh(&cfg);
        run.inner.store(99, Ordering::Relaxed);
        run.share_threads(jobs);
        run.inner.load(Ordering::Relaxed)
    };
    assert_eq!(share(4, 2), 2);
    assert_eq!(share(4, 1), 4);
    assert_eq!(share(4, 0), 4);
    assert_eq!(share(4, 4), 1);
    assert_eq!(share(4, 8), 1);
    assert_eq!(share(6, 4), 1);
    assert_eq!(share(6, 2), 3);
    assert_eq!(share(1, 3), 1);
    assert_eq!(share(0, 3), 1);
}

#[test]
fn a_cancelled_run_skips_every_seed_after_the_baseline() {
    let data = b"abcdabcdabcdabcd";
    let list = [
        manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::StockCli),
        manual_seed(SeedKind::Builtin { lgwin: 17 }, Role::Extra),
    ];
    let mut cfg = config(data, &list);
    cfg.cancel = Some(Arc::new(AtomicBool::new(true)));
    let result = run(&cfg).unwrap();
    assert_eq!(result.reports[0].status, Status::Verified);
    assert_eq!(result.reports[1].status, Status::SkippedTimeLimit);
    assert_eq!(result.reports[1].seed_bytes, None);
    assert!(result.time_limit_hit);
    // Without the flag both seeds are produced.
    cfg.cancel = None;
    let result = run(&cfg).unwrap();
    assert_eq!(result.reports[1].status, Status::Verified);
    assert!(result.reports[1].seed_bytes.is_some());
    assert!(!result.time_limit_hit);
}

fn builtin_bytes(data: &[u8], lgwin: u8) -> Vec<u8> {
    krapfli::serialize(&seeds::builtin_stream(data, lgwin)).unwrap()
}

/// `dedupe` over seeds given as (window, optimize) for `data`.
fn duplicates(data: &[u8], seeds_of: &[(u8, bool)]) -> Vec<Option<usize>> {
    let list: Vec<Seed> = seeds_of
        .iter()
        .map(|&(lgwin, optimize)| Seed {
            optimize,
            ..manual_seed(SeedKind::Builtin { lgwin }, Role::Extra)
        })
        .collect();
    let cfg = config(data, &list);
    let run = fresh(&cfg);
    let mut slots: Vec<Slot> = list
        .iter()
        .enumerate()
        .map(|(i, s)| Slot::new(i, s))
        .collect();
    for (slot, &(lgwin, _)) in slots.iter_mut().zip(seeds_of) {
        slot.raw = Some(builtin_bytes(data, lgwin));
    }
    produce::dedupe(&run, &mut slots);
    slots.iter().map(|s| s.report.duplicate_of).collect()
}

#[test]
fn seeds_that_differ_only_in_a_covering_window_are_optimized_once() {
    let data = b"abcabcabc".repeat(20);
    assert_eq!(
        duplicates(&data, &[(16, true), (22, true), (10, true), (12, true)]),
        [None, Some(0), Some(0), Some(0)]
    );
    // A seed that is not optimized neither is a duplicate nor hides a later one.
    assert_eq!(
        duplicates(&data, &[(16, false), (22, true), (12, true)]),
        [None, None, Some(1)]
    );
    assert_eq!(
        duplicates(&data, &[(16, true), (22, false), (12, true)]),
        [None, None, Some(0)]
    );
    // Different content is never a duplicate.
    let other = b"xyzxyzxyz".repeat(20);
    let mut slots_of_both = duplicates(&data, &[(16, true)]);
    slots_of_both.extend(duplicates(&other, &[(16, true)]));
    assert_eq!(slots_of_both, [None, None]);
}

#[test]
fn a_window_that_does_not_cover_the_input_is_not_a_duplicate() {
    // Window 10 reaches back 2^10 - 16 = 1008 bytes.
    let fits = vec![b'a'; 1008];
    assert_eq!(
        duplicates(&fits, &[(16, true), (10, true)]),
        [None, Some(0)]
    );
    let too_long = vec![b'a'; 1009];
    assert_eq!(
        duplicates(&too_long, &[(16, true), (10, true)]),
        [None, None]
    );
    assert_eq!(
        duplicates(&too_long, &[(10, true), (16, true)]),
        [None, None]
    );
    assert_eq!(
        duplicates(&too_long, &[(11, true), (10, true)]),
        [None, None]
    );
}

#[test]
fn derived_seeds_run_even_past_the_deadline_and_are_flagged() {
    let data = b"hello hello hello hello hello".repeat(10);
    let plan = seeds::plan(data.len(), 1, 24, None);
    let mut cfg = config(&data, &plan);
    cfg.cancel = Some(Arc::new(AtomicBool::new(true)));
    let result = run(&cfg).unwrap();
    assert!(result.reports[0].seed_bytes.is_some());
    assert!(!result.reports[0].derived);
    #[cfg(feature = "seed")]
    {
        assert!(result.reports[1].derived);
        assert_eq!(result.reports[1].status, Status::Verified);
    }
}

#[test]
fn stages_are_numbered_in_order_and_published_to_their_cell() {
    let all = [
        Stage::Queued,
        Stage::Reading,
        Stage::Baselines,
        Stage::Screening,
        Stage::Optimizing,
        Stage::Writing,
    ];
    for (i, stage) in all.into_iter().enumerate() {
        assert_eq!(usize::from(stage.to_u8()), i);
        assert_eq!(Stage::from_u8(stage.to_u8()), stage);
        let cell = AtomicU8::new(99);
        stage.publish(Some(&cell));
        assert_eq!(usize::from(cell.load(Ordering::Relaxed)), i);
    }
    assert_eq!(Stage::from_u8(6), Stage::Queued);
    assert_eq!(Stage::from_u8(255), Stage::Queued);
    // Publishing nowhere is allowed.
    Stage::Writing.publish(None);
    let labels: Vec<_> = all.iter().map(|s| s.label()).collect();
    assert_eq!(
        labels,
        [
            "waiting",
            "reading",
            "building baselines",
            "screening",
            "optimizing",
            "writing"
        ]
    );
}

#[test]
fn a_run_publishes_its_progress_and_stops_at_optimizing() {
    let data = b"hello hello hello hello".repeat(4);
    let plan = seeds::plan(data.len(), 1, 24, None);
    let cell = AtomicU8::new(Stage::Queued.to_u8());
    let mut cfg = config(&data, &plan);
    cfg.stage = Some(&cell);
    run(&cfg).unwrap();
    assert_eq!(
        Stage::from_u8(cell.load(Ordering::Relaxed)),
        Stage::Optimizing
    );
}

fn word_text(len: usize, mut state: u64) -> Vec<u8> {
    let words: [&[u8]; 12] = [
        b"the ",
        b"window ",
        b"stream ",
        b"brotli ",
        b"of ",
        b"and ",
        b"{\"id\": 42, ",
        b"\"name\": ",
        b"\"value\"}\n",
        b"encoder ",
        b"a ",
        b"literal ",
    ];
    let mut out = Vec::new();
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.extend_from_slice(words[usize::try_from(state % 12).unwrap()]);
    }
    out.truncate(len);
    out
}

fn pipeline_result(data: &[u8], level: u32, iterations: u32) -> PipelineResult {
    let plan = seeds::plan(data.len(), level, 24, None);
    let mut cfg = config(data, &plan);
    cfg.effort = Effort { level, seed: 0 };
    cfg.iterations = iterations;
    cfg.threads = 2;
    run(&cfg).unwrap()
}

// The measured sizes below hold for the reference seeds; the built-in streams used without
// the `seed` feature start elsewhere and stop gaining sooner.
#[cfg(feature = "seed")]
#[test]
fn each_extra_pass_of_the_top_tier_that_gains_is_followed_by_another() {
    // On this input the extra passes keep gaining for a while (measured:
    // 2602, 2590, 2587, 2584 bytes with 1, 2, 3, and 6 iterations).
    let data = word_text(20_000, 9);
    let sizes: Vec<usize> = [1, 2, 3, 6]
        .into_iter()
        .map(|iterations| pipeline_result(&data, 5, iterations).best.len())
        .collect();
    assert!(
        sizes.windows(2).all(|w| w[1] < w[0]),
        "sizes with 1, 2, 3, 6 iterations: {sizes:?}"
    );
}

#[test]
fn only_runs_above_effort_one_optimize_finalists() {
    let data = word_text(3000, 5);
    let low = pipeline_result(&data, 1, 1);
    assert!(low.reports.iter().all(|r| !r.finalist));
    let mid = pipeline_result(&data, 2, 1);
    let finalists: Vec<_> = mid.reports.iter().filter(|r| r.finalist).collect();
    assert!(mid.reports.iter().any(|r| r.finalist));
    for f in &finalists {
        assert!(f.screened_bytes.is_some());
        assert!(f.best_bytes <= f.screened_bytes);
    }
    // A higher effort never loses to a lower one.
    assert!(mid.best.len() <= low.best.len());
}

fn derivable_seed(lgwin: u8, role: Role, encode: bool) -> Seed {
    Seed {
        derive: crate::seeds::Derive::Window { encode },
        ..manual_seed(SeedKind::Builtin { lgwin }, role)
    }
}

/// `produce_all` over `list` for `data`: the status, derived flag, and stream
/// size of each seed.
fn produced(data: &[u8], list: &[Seed]) -> Vec<(Status, bool, Option<usize>)> {
    let cfg = config(data, list);
    let run = fresh(&cfg);
    let mut slots: Vec<Slot> = list
        .iter()
        .enumerate()
        .map(|(i, s)| Slot::new(i, s))
        .collect();
    produce::produce_all(&run, &mut slots).unwrap();
    slots
        .iter()
        .map(|s| {
            (
                s.report.status.clone(),
                s.report.derived,
                s.report.seed_bytes,
            )
        })
        .collect()
}

#[test]
fn a_derivable_seed_is_rewritten_from_the_stock_stream_without_the_encoder() {
    let data = b"abcabcabc".repeat(100);
    let list = [
        manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::StockCli),
        derivable_seed(22, Role::LibraryDefault, false),
    ];
    let got = produced(&data, &list);
    assert_eq!(
        got[0],
        (
            Status::Verified,
            false,
            Some(builtin_bytes(&data, 16).len())
        )
    );
    assert_eq!(got[1].0, Status::Verified);
    assert!(got[1].1, "derived");
    assert!(got[1].2.is_some());
}

#[test]
fn an_underivable_seed_runs_the_encoder_only_when_allowed() {
    // Window 10 reaches back 1008 bytes: it cannot be derived for this input.
    let data = b"abcabcabc".repeat(300);
    let stock = || manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::StockCli);
    let skipped = produced(&data, &[stock(), derivable_seed(10, Role::Extra, false)]);
    assert_eq!(
        skipped[1],
        (
            Status::Skipped(
                "not derivable from the stock seed; effort 1 does not run the encoder twice"
            ),
            false,
            None
        )
    );
    let encoded = produced(&data, &[stock(), derivable_seed(10, Role::Extra, true)]);
    assert_eq!(encoded[1].0, Status::Verified);
    assert!(!encoded[1].1, "encoded, not derived");
    assert!(encoded[1].2.is_some());
    // Without any stock seed nothing can be derived.
    let orphan = produced(&data, &[derivable_seed(22, Role::Extra, false)]);
    assert!(matches!(orphan[0].0, Status::Skipped(_)));
    let orphan = produced(&data, &[derivable_seed(22, Role::Extra, true)]);
    assert_eq!(
        (orphan[0].0.clone(), orphan[0].1),
        (Status::Verified, false)
    );
}
