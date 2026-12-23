// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::*;
use crate::shared::fast_log::fast_log2;

/// Prices `data` from its start, returning one cost per byte.
fn costs(data: &[u8]) -> Vec<f32> {
    let mut cost = vec![0f32; data.len()];
    let mut arena = LiteralCostArena::default();
    estimate_bit_costs_for_literals(
        RingSpan {
            data,
            pos: 0,
            mask: usize::MAX,
            len: data.len(),
        },
        &mut arena,
        &mut cost,
    );
    cost
}

/// Prices `data` with both models, reading logarithms through `log2`.
fn both_models(data: &[u8], logs: WindowLog2<'_>) -> [Vec<f32>; 2] {
    let mut histogram = vec![0u32; UTF8_POSITIONS * 256];
    let mut utf8 = vec![0f32; data.len()];
    let mut binary = vec![0f32; data.len()];
    estimate_utf8(data, &mut histogram, logs, &mut utf8);
    estimate_binary(data, &mut histogram, logs, &mut binary);
    [utf8, binary]
}

#[test]
fn the_log2_tail_matches_fast_log2_for_every_count() {
    let tail = build_log2_tail();
    assert!(tail.is_some());
    let logs = WindowLog2 {
        tail: tail.as_deref(),
    };
    // Past the window's end the lookup computes the value instead.
    for count in 0..LOG2_WINDOW_END + 16 {
        assert_eq!(
            logs.get(count).to_bits(),
            fast_log2(count).to_bits(),
            "count {count}"
        );
    }
}

#[test]
fn a_missing_log2_tail_computes_the_logarithm() {
    let logs = WindowLog2 { tail: None };
    for count in [0, 1, 255, 256, 300, LOG2_WINDOW_END - 1, LOG2_WINDOW_END] {
        assert_eq!(logs.get(count).to_bits(), fast_log2(count).to_bits());
    }
}

#[test]
fn the_log2_tail_prices_like_the_computed_logarithm() {
    // A run of one byte drives both counts to the window's full width, and
    // the mixed blocks keep the per-symbol counts either side of 256.
    let run = vec![0u8; 9000];
    let text = "naïve café, the quick brown fox ".repeat(300).into_bytes();
    let binary: Vec<u8> = (0..9000u32).map(|i| ((i * i) >> 5) as u8).collect();
    let tail = build_log2_tail();
    for data in [&run[..], &text, &binary, &binary[..256], &binary[..255]] {
        let computed = both_models(data, WindowLog2 { tail: None });
        let tabulated = both_models(
            data,
            WindowLog2 {
                tail: tail.as_deref(),
            },
        );
        for (computed, tabulated) in computed.iter().zip(&tabulated) {
            assert!(
                computed
                    .iter()
                    .zip(tabulated)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} bytes",
                data.len()
            );
        }
    }
}

#[test]
fn only_a_block_of_table_length_builds_the_log2_tail() {
    let data = vec![b'a'; LOG2_TABLE.len()];
    let mut arena = LiteralCostArena::default();
    let empty = arena.retained_bytes();
    let mut cost = vec![0f32; data.len()];

    let short = data.len() - 1;
    estimate_bit_costs_for_literals(
        RingSpan {
            data: &data,
            pos: 0,
            mask: usize::MAX,
            len: short,
        },
        &mut arena,
        &mut cost,
    );
    assert!(arena.log2_tail.is_none());
    assert_eq!(arena.retained_bytes(), empty);

    estimate_bit_costs_for_literals(
        RingSpan {
            data: &data,
            pos: 0,
            mask: usize::MAX,
            len: data.len(),
        },
        &mut arena,
        &mut cost,
    );
    assert!(arena.log2_tail.is_some());
    assert_eq!(
        arena.retained_bytes(),
        empty + LOG2_TAIL_LEN * size_of::<f64>()
    );

    // A later short block keeps the tail, and its costs are unchanged.
    let mut again = vec![0f32; short];
    estimate_bit_costs_for_literals(
        RingSpan {
            data: &data,
            pos: 0,
            mask: usize::MAX,
            len: short,
        },
        &mut arena,
        &mut again,
    );
    let mut fresh = vec![0f32; short];
    let mut arena = LiteralCostArena::default();
    estimate_bit_costs_for_literals(
        RingSpan {
            data: &data,
            pos: 0,
            mask: usize::MAX,
            len: short,
        },
        &mut arena,
        &mut fresh,
    );
    assert_eq!(again, fresh);
}

#[test]
fn the_position_classes_follow_the_reference() {
    // ASCII resets to the first class.
    assert_eq!(utf8_position(0, usize::from(b'a'), 2), 0);
    // A lead byte promises a continuation.
    assert_eq!(utf8_position(0, 0xC3, 2), 1);
    // A continuation after a two-byte lead completes the sequence.
    assert_eq!(utf8_position(0xC3, 0xA9, 2), 0);
    // A continuation after a three-byte lead promises another.
    assert_eq!(utf8_position(0xE2, 0x82, 2), 2);
    // The clamp caps the class the model will use.
    assert_eq!(utf8_position(0xE2, 0x82, 1), 1);
    assert_eq!(utf8_position(0, 0xC3, 0), 0);
}

#[test]
fn barely_any_multi_byte_content_drops_to_one_class() {
    let ascii = vec![b'a'; 4096];
    assert_eq!(decide_multi_byte_stats_level(&ascii), 0);

    let mut text = Vec::new();
    while text.len() < 4096 {
        text.extend_from_slice("héllo wörld ".as_bytes());
    }
    assert_eq!(decide_multi_byte_stats_level(&text), 1);
}

#[test]
fn a_predictable_byte_costs_less_than_a_surprising_one() {
    // A long run of one byte with a single intruder: the run is nearly
    // free and the intruder is not.
    let mut data = vec![b'a'; 3000];
    data[2500] = b'Z';
    let cost = costs(&data);
    assert!(
        cost[2500] > cost[2400] * 4.0,
        "{} vs {}",
        cost[2500],
        cost[2400]
    );
}

#[test]
fn no_cost_falls_below_the_half_bit_floor() {
    // Below one bit the reference halves and re-centres, so nothing can be
    // cheaper than half a bit.
    let data = vec![b'q'; 8000];
    for (index, &bits) in costs(&data).iter().enumerate() {
        assert!(bits >= 0.5, "byte {index} cost {bits}");
    }
}

#[test]
fn the_prologue_surcharge_grows_and_then_vanishes() {
    // Over a uniform block every literal has the same underlying cost, so
    // what is left is the surcharge alone: it starts at `PROLOGUE_BASE`,
    // rises across the prologue and stops dead at its end.
    let data = vec![b'x'; 8000];
    let cost = costs(&data);
    let base = cost[PROLOGUE_LENGTH];

    assert!((f64::from(cost[0]) - f64::from(base) - PROLOGUE_BASE).abs() < 1e-6);
    assert!(cost[0] < cost[100]);
    assert!(cost[100] < cost[1900]);
    assert!(cost[1999] > cost[PROLOGUE_LENGTH]);
    // Past the prologue the surcharge is gone entirely.
    assert_eq!(cost[PROLOGUE_LENGTH], cost[PROLOGUE_LENGTH + 500]);
    // The last prologue byte carries very nearly the full surcharge.
    let last = f64::from(cost[PROLOGUE_LENGTH - 1]) - f64::from(base);
    assert!((last - (PROLOGUE_BASE + PROLOGUE_MULTIPLIER * 1999.0)).abs() < 1e-6);
}

#[test]
fn text_and_binary_take_different_paths() {
    // The same length of input, priced by the two models: the UTF-8 one
    // uses a narrower window, so its costs react to local structure.
    let mut text = Vec::new();
    while text.len() < 4000 {
        text.extend_from_slice("naïve café ".as_bytes());
    }
    text.truncate(4000);
    assert!(is_mostly_utf8(&text, 0, usize::MAX, text.len()));

    let binary: Vec<u8> = (0..4000u32).map(|i| (i * 37 % 256) as u8).collect();
    assert!(!is_mostly_utf8(&binary, 0, usize::MAX, binary.len()));

    // Both price every byte, and neither produces a NaN or a negative.
    for data in [text, binary] {
        for &bits in &costs(&data) {
            assert!(bits.is_finite() && bits > 0.0, "cost was {bits}");
        }
    }
}

#[test]
fn an_empty_block_prices_nothing() {
    assert_eq!(costs(b""), [] as [f32; 0]);
}

#[test]
fn a_wrapping_block_prices_the_same_bytes() {
    let text = b"the quick brown fox jumps over the lazy dog, twice over";
    let mut ring = vec![0u8; 128];
    let mask = ring.len() - 1;
    let start = ring.len() - 20;
    for (offset, &byte) in text.iter().enumerate() {
        ring[(start + offset) & mask] = byte;
    }
    let mut wrapped = vec![0f32; text.len()];
    let mut arena = LiteralCostArena::default();
    estimate_bit_costs_for_literals(
        RingSpan {
            data: &ring,
            pos: start,
            mask,
            len: text.len(),
        },
        &mut arena,
        &mut wrapped,
    );
    assert_eq!(wrapped, costs(text));
}

#[test]
fn the_arena_can_be_reused_without_changing_the_result() {
    let first = b"the first block of literals, long enough to matter a bit";
    let second: Vec<u8> = (0..3000u32).map(|i| (i * 11 % 256) as u8).collect();
    let mut arena = LiteralCostArena::default();

    let mut once = vec![0f32; second.len()];
    estimate_bit_costs_for_literals(
        RingSpan {
            data: &second,
            pos: 0,
            mask: usize::MAX,
            len: second.len(),
        },
        &mut arena,
        &mut once,
    );

    let mut scratch = vec![0f32; first.len()];
    let mut reused = LiteralCostArena::default();
    estimate_bit_costs_for_literals(
        RingSpan {
            data: first,
            pos: 0,
            mask: usize::MAX,
            len: first.len(),
        },
        &mut reused,
        &mut scratch,
    );
    let mut twice = vec![0f32; second.len()];
    estimate_bit_costs_for_literals(
        RingSpan {
            data: &second,
            pos: 0,
            mask: usize::MAX,
            len: second.len(),
        },
        &mut reused,
        &mut twice,
    );
    assert_eq!(once, twice);
}

#[test]
fn the_log2_tail_reaches_the_largest_count_a_window_holds() {
    // A binary window full of one byte value counts `2 * half` of it; that
    // logarithm must come from the table, not be computed per byte.
    let largest = 2 * BINARY_WINDOW_HALF;
    assert_eq!(LOG2_TABLE.len() + LOG2_TAIL_LEN, largest + 1);
}

#[test]
fn the_byte_0x80_is_a_continuation_byte() {
    // 0x80 is the lowest continuation byte: after a three-byte lead it
    // promises another continuation, after a two-byte lead it ends the
    // sequence.
    assert_eq!(utf8_position(0xE2, 0x80, 2), 2);
    assert_eq!(utf8_position(0xC3, 0x80, 2), 0);
    assert_eq!(utf8_position(0, 0x7F, 2), 0);
}

#[test]
fn a_wrapping_block_is_read_through_the_mask() {
    // Masked positions 8..16 then 0..8 hold the text; the bytes past the
    // mask, which a plain slice would return, do not.
    let data: Vec<u8> = (0..32u8).collect();
    let mut scratch = Vec::new();
    let block = contiguous_block(&data, 8, 15, 16, &mut scratch);
    let expected: Vec<u8> = (8..16u8).chain(0..8).collect();
    assert_eq!(block, &expected[..]);
    // A block that does not wrap is borrowed as it is.
    let mut scratch = Vec::new();
    assert_eq!(
        contiguous_block(&data, 2, 15, 8, &mut scratch),
        &data[2..10]
    );
    assert_eq!(scratch, [0u8; 0]);
}
