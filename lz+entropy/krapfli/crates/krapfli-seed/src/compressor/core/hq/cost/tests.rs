// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::*;
use crate::shared::distance::DistanceParams;

/// The distance alphabet a default-parameter stream uses.
fn alphabet() -> usize {
    DistanceParams::default().alphabet_size_limit as usize
}

#[test]
fn a_missing_symbol_costs_more_than_a_rare_one() {
    let mut histogram = vec![0u32; 8];
    histogram[0] = 1000;
    histogram[1] = 1;
    let mut cost = vec![0f32; 8];
    set_cost(&histogram, false, &mut cost);
    assert!(cost[0] < cost[1], "{cost:?}");
    assert!(cost[1] < cost[2], "a missing symbol was not the dearest");
}

#[test]
fn a_literal_histogram_does_not_inflate_its_missing_symbols() {
    // The non-literal form counts the missing symbols into the total
    // first, so it prices them higher.
    let mut histogram = vec![0u32; 64];
    histogram[0] = 100;
    let mut literal = vec![0f32; 64];
    let mut other = vec![0f32; 64];
    set_cost(&histogram, true, &mut literal);
    set_cost(&histogram, false, &mut other);
    assert!(literal[1] < other[1]);
}

#[test]
fn no_symbol_costs_less_than_one_bit() {
    let mut histogram = vec![0u32; 4];
    histogram[0] = 1_000_000;
    histogram[1] = 1;
    let mut cost = vec![0f32; 4];
    set_cost(&histogram, true, &mut cost);
    assert_eq!(cost[0], 1.0);
}

#[test]
fn the_literal_prior_prices_every_command_symbol() {
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(4096, alphabet());
    let data = vec![b'a'; 4096];
    model.set_from_literal_costs(0, &data, usize::MAX, 4096);
    // `log2(11 + symbol)`, narrowed once.
    assert_eq!(model.command_cost(0), fast_log2(11) as f32);
    assert_eq!(model.command_cost(5), fast_log2(16) as f32);
    assert_eq!(model.distance_cost(0), fast_log2(20) as f32);
    assert_eq!(model.min_cost_cmd(), fast_log2(11) as f32);
}

#[test]
fn length_prices_preserve_symbol_cost_bits_across_model_rebuilds() {
    let data = b"abcabcabcabcabcabcabcabcabcabcabcabc".repeat(1024);
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(data.len(), alphabet());
    let commands = [Command::new(&DistanceParams::default(), 3, 20, 0, 3)];
    let mut scratch = [INFINITY; 32];
    for use_commands in [false, true, false] {
        if use_commands {
            model.set_from_commands(
                RingSpan {
                    data: &data,
                    pos: 0,
                    mask: usize::MAX,
                    len: data.len(),
                },
                &commands,
                0,
            );
        } else {
            model.set_from_literal_costs(0, &data, usize::MAX, data.len());
        }
        for use_last in [false, true] {
            for insert in 0..24 {
                for copy in 0..24 {
                    let symbol = combine_length_codes(insert, copy, use_last);
                    assert_eq!(
                        model.command_costs(insert, use_last, &mut scratch)[usize::from(copy)]
                            .to_bits(),
                        model.command_cost(symbol).to_bits(),
                        "insert {insert}, copy {copy}, last {use_last}, histogram {use_commands}",
                    );
                }
            }
        }
    }
}

#[test]
fn length_prices_grow_and_rebuild_after_shorter_blocks() {
    let data = b"abcabcabcabcabcabcabcabcabcabcabcabc".repeat(1024);
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(data.len(), alphabet());
    let mut scratch = [INFINITY; 32];
    for length in [0, 1, 44, 127, 128, 129, data.len(), 3, 128] {
        model.set_from_literal_costs(0, &data, usize::MAX, length);
        let capacity = model.cost_cmd.capacity();
        if length < COMMAND_PRICE_CACHE_MIN_BYTES {
            assert_eq!(model.cost_cmd.len(), NUM_COMMAND_SYMBOLS);
        }
        for insert in 0..=insert_length_code(length) {
            for use_last in [false, true] {
                for copy in 0..24 {
                    assert_eq!(
                        model.command_costs(insert, use_last, &mut scratch)[usize::from(copy)]
                            .to_bits(),
                        model
                            .command_cost(combine_length_codes(insert, copy, use_last))
                            .to_bits(),
                    );
                }
            }
        }
        model.set_from_commands(
            RingSpan {
                data: &data,
                pos: 0,
                mask: usize::MAX,
                len: length,
            },
            &[],
            0,
        );
        assert_eq!(model.cost_cmd.capacity(), capacity);
        assert_eq!(
            model.command_costs(0, true, &mut scratch)[0],
            model.command_cost(0)
        );
    }
}

#[test]
fn short_price_models_keep_symbol_storage_and_reject_non_symbols() {
    let data = b"The quick brown fox jumps over the lazy dog.";
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(data.len(), alphabet());
    let capacity = model.cost_cmd.capacity();
    model.set_from_literal_costs(0, data, usize::MAX, data.len());
    assert_eq!(model.cost_cmd.capacity(), capacity);
    assert_eq!(model.command_cost(NUM_COMMAND_SYMBOLS as u16), INFINITY);
    // The appended cache must never extend the command-symbol alphabet.
    model.prepare_command_costs(1 << 15);
    assert_eq!(model.command_cost(NUM_COMMAND_SYMBOLS as u16), INFINITY);
    assert_eq!(model.command_cost(u16::MAX), INFINITY);
}

#[test]
fn cumulative_literal_costs_are_monotone_and_additive() {
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(4096, alphabet());
    let data: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 256) as u8).collect();
    model.set_from_literal_costs(0, &data, usize::MAX, 4096);

    assert_eq!(model.literal_costs(0, 0), 0.0);
    let whole = model.literal_costs(0, 4096);
    let first = model.literal_costs(0, 2000);
    let second = model.literal_costs(2000, 4096);
    assert!(whole > 0.0);
    // Additive to within one rounding of the running sum.
    assert!((whole - (first + second)).abs() <= whole.abs() * f32::EPSILON * 4.0);
    for split in [1usize, 100, 1000, 4095] {
        assert!(model.literal_costs(0, split) <= model.literal_costs(0, split + 1));
    }
}

#[test]
fn the_carry_beats_a_plain_running_sum() {
    // Over a long block of small equal costs a naive `f32` sum stalls once
    // the total outgrows the addend; the carry does not.
    let count = 200_000usize;
    // A cost with no exact binary representation, so the running sum loses
    // a little of every addend once it has grown.
    let addend = 3.7f32;
    let mut with_carry = vec![0f32; count + 2];
    for slot in &mut with_carry[1..=count] {
        *slot = addend;
    }
    accumulate_literal_costs(&mut with_carry, count);

    let mut naive = 0f32;
    for _ in 0..count {
        naive += addend;
    }
    let exact = f64::from(addend) * count as f64;
    let carried_error = (f64::from(with_carry[count]) - exact).abs();
    let naive_error = (f64::from(naive) - exact).abs();
    assert!(
        naive_error > carried_error * 100.0,
        "carry {} (error {carried_error}), naive {naive} (error {naive_error})",
        with_carry[count]
    );
}

#[test]
fn a_command_model_prices_the_symbols_it_saw() {
    let dist = DistanceParams::default();
    let data = vec![b'z'; 4096];
    // Twenty identical commands: their symbols become cheap and everything
    // else becomes the missing-symbol price.
    let commands: Vec<Command> = (0..20)
        .map(|_| Command::new(&dist, 4, 20, 0, 100))
        .collect();

    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(4096, alphabet());
    model.set_from_commands(
        RingSpan {
            data: &data,
            pos: 200,
            mask: usize::MAX,
            len: 2048,
        },
        &commands,
        0,
    );

    let used = commands[0].cmd_prefix;
    let unused = (0..NUM_COMMAND_SYMBOLS as u16)
        .find(|&symbol| symbol != used)
        .expect("another symbol exists");
    assert!(model.command_cost(used) < model.command_cost(unused));
    assert!(model.min_cost_cmd() <= model.command_cost(used));
}

#[test]
fn an_empty_command_list_still_prices_every_symbol() {
    let data = vec![b'q'; 1024];
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(1024, alphabet());
    model.set_from_commands(
        RingSpan {
            data: &data,
            pos: 0,
            mask: usize::MAX,
            len: 1024,
        },
        &[],
        0,
    );
    for symbol in [0u16, 1, 100, (NUM_COMMAND_SYMBOLS - 1) as u16] {
        assert!(model.command_cost(symbol).is_finite());
    }
    assert!(model.literal_costs(0, 1024).is_finite());
}

#[test]
fn rebuilding_the_model_does_not_carry_state_over() {
    let dist = DistanceParams::default();
    let data = vec![b'k'; 4096];
    let commands: Vec<Command> = (0..8).map(|_| Command::new(&dist, 2, 10, 0, 60)).collect();

    let mut fresh = ZopfliCostModel::new(alphabet());
    fresh.reserve(4096, alphabet());
    fresh.set_from_commands(
        RingSpan {
            data: &data,
            pos: 100,
            mask: usize::MAX,
            len: 1024,
        },
        &commands,
        0,
    );

    let mut reused = ZopfliCostModel::new(alphabet());
    reused.reserve(4096, alphabet());
    reused.set_from_literal_costs(0, &data, usize::MAX, 4096);
    reused.set_from_commands(
        RingSpan {
            data: &data,
            pos: 100,
            mask: usize::MAX,
            len: 1024,
        },
        &commands,
        0,
    );

    for symbol in 0..NUM_COMMAND_SYMBOLS as u16 {
        assert_eq!(fresh.command_cost(symbol), reused.command_cost(symbol));
    }
    assert_eq!(fresh.literal_costs(0, 1024), reused.literal_costs(0, 1024));
}

#[test]
fn reserving_grows_the_model_without_changing_its_prices() {
    let data: Vec<u8> = (0..8192u32).map(|i| (i % 251) as u8).collect();
    let mut small = ZopfliCostModel::new(alphabet());
    small.reserve(1024, alphabet());
    small.reserve(8192, alphabet());
    small.set_from_literal_costs(0, &data, usize::MAX, 8192);

    let mut large = ZopfliCostModel::new(alphabet());
    large.reserve(8192, alphabet());
    large.set_from_literal_costs(0, &data, usize::MAX, 8192);

    assert_eq!(small.literal_costs(0, 8192), large.literal_costs(0, 8192));
}

#[test]
fn reserving_a_wider_distance_alphabet_grows_its_prices() {
    let mut model = ZopfliCostModel::new(16);
    model.reserve(64, alphabet());
    assert_eq!(model.cost_dist.len(), alphabet());
    // A narrower one keeps the storage.
    model.reserve(64, 16);
    assert_eq!(model.cost_dist.len(), alphabet());
}

#[test]
fn blocks_from_the_cache_threshold_up_serve_length_prices_from_the_cache() {
    let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    for length in [COMMAND_PRICE_CACHE_MIN_BYTES, 4096] {
        let mut model = ZopfliCostModel::new(alphabet());
        model.reserve(length, alphabet());
        model.set_from_literal_costs(0, &data, usize::MAX, length);
        // One row of 64 prices per insert code the block can reach.
        let rows = usize::from(insert_length_code(length)) + 1;
        assert_eq!(model.cost_cmd.len(), NUM_COMMAND_SYMBOLS + rows * 64);
        for insert in [0, insert_length_code(length)] {
            for use_last in [false, true] {
                let mut scratch = [INFINITY; 32];
                let scratch_ptr: *const [f32; 32] = &raw const scratch;
                let prices = model.command_costs(insert, use_last, &mut scratch);
                assert!(
                    !core::ptr::eq(prices, scratch_ptr),
                    "length {length}, insert {insert}: priced in scratch"
                );
            }
        }
    }
    // Below the threshold the scratch is used.
    let mut model = ZopfliCostModel::new(alphabet());
    model.reserve(64, alphabet());
    model.set_from_literal_costs(0, &data, usize::MAX, COMMAND_PRICE_CACHE_MIN_BYTES - 1);
    assert_eq!(model.cost_cmd.len(), NUM_COMMAND_SYMBOLS);
    let mut scratch = [INFINITY; 32];
    let scratch_ptr: *const [f32; 32] = &raw const scratch;
    assert!(core::ptr::eq(
        model.command_costs(0, false, &mut scratch),
        scratch_ptr
    ));
}
