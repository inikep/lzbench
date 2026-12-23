#![allow(
// SPDX-License-Identifier: MIT
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
use super::*;
use crate::pipeline::test_util::{config, fresh, manual_seed};
use crate::seeds::{Role, Seed, SeedKind};

fn stream() -> Arc<Stream> {
    Arc::new(Stream {
        window_bits: 16,
        meta_blocks: Vec::new(),
    })
}

#[test]
fn finalists_are_the_best_of_each_group_in_any_order() {
    // (group, size, index)
    let offers = [
        (1, 100, 0),
        (5, 90, 1),
        (5, 95, 2),
        (100, 80, 3),
        (100, 85, 4),
        (1000, 70, 5),
    ];
    let mut forward = Kept::new(100);
    let mut backward = Kept::new(100);
    for &(g, len, i) in &offers {
        forward.offer(g, &(len, i, stream()));
    }
    for &(g, len, i) in offers.iter().rev() {
        backward.offer(g, &(len, i, stream()));
    }
    let ids = |k: Kept| {
        k.finalists()
            .into_iter()
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    // Group 5 (levels 2 to 5) and 10: seed 1; group 100: seed 3; 1000 is
    // above the effort.
    assert_eq!(ids(forward), [1, 3]);
    assert_eq!(ids(backward), [1, 3]);
    let mut low = Kept::new(10);
    for &(g, len, i) in &offers {
        low.offer(g, &(len, i, stream()));
    }
    assert_eq!(ids(low), [1]);
    // Ties go to the earlier seed.
    let mut tie = Kept::new(5);
    tie.offer(5, &(50, 7, stream()));
    tie.offer(1, &(50, 2, stream()));
    assert_eq!(ids(tie), [2]);
    assert_eq!(preset(1), 1);
    assert_eq!(preset(5), 5);
    assert_eq!(preset(7), BASIN_GROUP);
    assert_eq!(preset(100), 100);
    assert_eq!(preset(101), 1000);
}

fn slot_of(index: usize, group: u32, len: usize, optimize: bool) -> (Seed, Slot) {
    let seed = Seed {
        optimize,
        group,
        ..manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra)
    };
    let mut slot = Slot::new(index, &seed);
    slot.raw = Some(vec![0; len]);
    (seed, slot)
}

/// The indices `screened` lists for seeds given as (group, stream size).
fn screened_of(specs: &[(u32, usize)]) -> (Vec<usize>, Vec<Option<String>>) {
    let (seeds, mut slots): (Vec<Seed>, Vec<Slot>) = specs
        .iter()
        .enumerate()
        .map(|(i, &(group, len))| slot_of(i, group, len, true))
        .unzip();
    let cfg = config(b"", &seeds);
    let run = fresh(&cfg);
    let list = screened(&run, &mut slots);
    (list, slots.into_iter().map(|s| s.report.note).collect())
}

#[test]
fn a_seed_is_screened_up_to_one_percent_above_the_smallest_of_its_groups() {
    let (list, notes) = screened_of(&[(1, 10_000), (1, 10_100), (1, 10_101)]);
    assert_eq!(list, [0, 1]);
    assert_eq!(notes[0], None);
    assert_eq!(notes[1], None);
    assert_eq!(
        notes[2].as_deref(),
        Some("not optimized: seed stream more than 1% larger")
    );
    // Streams below 1000 bytes get no margin at all.
    let (list, _) = screened_of(&[(1, 900), (1, 901)]);
    assert_eq!(list, [0]);
}

#[test]
fn the_margin_is_measured_against_the_seeds_of_the_same_and_lower_groups() {
    // A seed is not compared with a smaller stream of a higher group.
    let (list, _) = screened_of(&[(1, 30_000), (5, 10_000)]);
    assert_eq!(list, [0, 1]);
    // Nor does it escape the comparison with a lower group.
    let (list, _) = screened_of(&[(1, 20_000), (5, 30_000)]);
    assert_eq!(list, [0]);
    // Peers of the same group are compared.
    let (list, _) = screened_of(&[(5, 10_000), (5, 10_150)]);
    assert_eq!(list, [0]);
    // A basin seed is screened whatever its size.
    let (list, notes) = screened_of(&[(1, 10_000), (BASIN_GROUP, 90_000)]);
    assert_eq!(list, [0, 1]);
    assert_eq!(notes[1], None);
}

#[test]
fn seeds_without_a_stream_that_are_not_optimized_or_are_duplicates_are_not_screened() {
    let (seeds, mut slots): (Vec<Seed>, Vec<Slot>) = [
        slot_of(0, 1, 100, true),
        slot_of(1, 1, 100, false),
        slot_of(2, 1, 100, true),
        slot_of(3, 1, 100, true),
    ]
    .into_iter()
    .unzip();
    slots[2].raw = None;
    slots[3].report.duplicate_of = Some(0);
    let cfg = config(b"", &seeds);
    let run = fresh(&cfg);
    assert_eq!(screened(&run, &mut slots), [0]);
    assert_eq!(slots[3].report.note, None);
}

fn repetitive() -> Vec<u8> {
    b"hello brotli world. ".repeat(40)
}

fn raw_of(data: &[u8]) -> Vec<u8> {
    serialize(&crate::seeds::builtin_stream(data, 16)).unwrap()
}

fn limits_for(data: &[u8]) -> krapfli::Limits {
    krapfli::Limits {
        max_output_bytes: data.len(),
        max_memory_bytes: krapfli::Limits::DEFAULT_MAX_MEMORY,
    }
}

#[test]
fn screening_a_seed_keeps_the_smaller_stream_and_offers_it_for_the_full_effort() {
    let data = repetitive();
    let raw = raw_of(&data);
    let list = [manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra)];
    let cfg = config(&data, &list);
    let run = fresh(&cfg);
    let kept = Mutex::new(Kept::new(5));
    let out = screen_one(&run, &raw, (0, 1), &kept);
    let best = out.best.clone().unwrap();
    assert!(best.len() < raw.len());
    assert_eq!(out.screened, Some(best.len()));
    assert_eq!(out.note, None);
    assert_eq!(krapfli::decode(&best, &limits_for(&data)).unwrap(), data);
    let finalists = lock(&kept).best.iter().filter(|(_, e)| e.is_some()).count();
    assert_eq!(finalists, 1);
    // Screening the optimized stream again finds nothing smaller: the
    // screened size is the stream's own and no replacement is offered.
    let again = screen_one(&run, &best, (0, 1), &Mutex::new(Kept::new(5)));
    assert_eq!(again.screened, Some(best.len()));
    assert_eq!(again.best, None);
}

#[test]
fn screening_is_skipped_once_the_run_is_cancelled_and_bad_streams_are_noted() {
    let data = repetitive();
    let raw = raw_of(&data);
    let list = [manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra)];
    let mut cfg = config(&data, &list);
    cfg.cancel = Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
    let run = fresh(&cfg);
    let kept = Mutex::new(Kept::new(5));
    let out = screen_one(&run, &raw, (0, 1), &kept);
    assert_eq!((out.best, out.screened, out.note), (None, None, None));
    assert!(lock(&kept).best.iter().all(|(_, e)| e.is_none()));
    let cfg = config(&data, &list);
    let run = fresh(&cfg);
    let out = screen_one(&run, &[0xFF, 0xFF, 0xFF], (0, 1), &kept);
    assert_eq!((out.best, out.screened), (None, None));
    let note = out.note.unwrap();
    assert!(note.starts_with("seed stream not parseable: "), "{note}");
}

#[test]
fn an_outcome_updates_its_slot_and_keeps_earlier_facts_when_empty() {
    let (_, mut slot) = slot_of(0, 1, 100, true);
    slot.report.elapsed = Duration::from_secs(1);
    apply(
        &mut slot,
        Outcome {
            best: Some(vec![1; 50]),
            screened: Some(60),
            note: Some("first".to_string()),
            elapsed: Duration::from_secs(2),
        },
    );
    assert_eq!(slot.report.elapsed, Duration::from_secs(3));
    assert_eq!(slot.report.screened_bytes, Some(60));
    assert_eq!(slot.report.note.as_deref(), Some("first"));
    assert_eq!(slot.best, Some(vec![1; 50]));
    apply(
        &mut slot,
        Outcome {
            best: None,
            screened: None,
            note: None,
            elapsed: Duration::ZERO,
        },
    );
    assert_eq!(slot.report.elapsed, Duration::from_secs(3));
    assert_eq!(slot.report.screened_bytes, Some(60));
    assert_eq!(slot.report.note.as_deref(), Some("first"));
    assert_eq!(slot.best, Some(vec![1; 50]));
}

#[test]
fn a_stream_of_other_data_is_never_returned_as_verified() {
    let data = repetitive();
    let list = [manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra)];
    let cfg = config(&data, &list);
    let run = fresh(&cfg);
    let other = vec![b'z'; data.len()];
    let stream = parse(&raw_of(&other), &limits_for(&other)).unwrap();
    let mut note = None;
    assert_eq!(serialize_verified(&run, &stream, &mut note), None);
    let text = note.unwrap();
    assert!(
        text.starts_with("optimized stream rejected: decoded bytes differ"),
        "{text}"
    );
    // The right stream verifies without a note, in its smaller form.
    let stream = parse(&raw_of(&data), &limits_for(&data)).unwrap();
    let mut note = None;
    let bytes = serialize_verified(&run, &stream, &mut note).unwrap();
    assert_eq!(note, None);
    assert_eq!(krapfli::decode(&bytes, &limits_for(&data)).unwrap(), data);
    assert!(bytes.len() <= serialize(&stream).unwrap().len());
}

#[test]
fn a_tier_returns_a_verified_serialization_and_the_optimized_stream() {
    let data = repetitive();
    let list = [manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra)];
    let cfg = config(&data, &list);
    let run = fresh(&cfg);
    let stream = parse(&raw_of(&data), &limits_for(&data)).unwrap();
    let mut note = None;
    let effort = Effort { level: 1, seed: 0 };
    let (bytes, optimized) = stage(&run, &stream, &effort, &mut note).unwrap();
    let bytes = bytes.unwrap();
    assert_eq!(note, None);
    assert!(bytes.len() < raw_of(&data).len());
    assert_eq!(krapfli::decode(&bytes, &limits_for(&data)).unwrap(), data);
    assert!(serialize(&optimized).unwrap().len() >= bytes.len());
    // A stream that does not decode to the input yields no verified bytes.
    let other = vec![b'z'; data.len()];
    let wrong = parse(&raw_of(&other), &limits_for(&other)).unwrap();
    let mut note = None;
    match stage(&run, &wrong, &effort, &mut note) {
        Some((bytes, _)) => assert_eq!(bytes, None),
        None => assert!(note.unwrap().starts_with("optimizer failed: ")),
    }
}

#[test]
fn extra_passes_stop_at_the_first_one_without_a_gain() {
    let data = repetitive();
    let list = [manual_seed(SeedKind::Builtin { lgwin: 16 }, Role::Extra)];
    let mut cfg = config(&data, &list);
    cfg.effort.level = 5;
    // Far more passes than the time limit allows: only stopping early ends
    // the chain before it.
    cfg.iterations = u32::MAX;
    cfg.deadline = Some(Instant::now() + Duration::from_secs(8));
    let run = fresh(&cfg);
    let stream = parse(&raw_of(&data), &limits_for(&data)).unwrap();
    let out = chain(&run, &stream, 5);
    assert!(out.best.is_some());
    assert!(!run.expired());
}
