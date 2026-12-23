// SPDX-License-Identifier: MIT
//! Tests of the meta-block bit stream writer.

use super::context_map::*;
use super::*;
use crate::shared::ringbuffer::Window;

mod context_map;

#[test]
fn block_length_codes_cover_their_ranges() {
    for &(offset, nbits) in &PREFIX_CODE_RANGES {
        let last = offset + (1u32 << nbits) - 1;
        let (code, extra_bits, extra) = block_length_code(offset);
        assert_eq!(PREFIX_CODE_RANGES[code].0, offset);
        assert_eq!(extra_bits, nbits);
        assert_eq!(extra, 0);
        let (code, _, extra) = block_length_code(last.min(1 << 24));
        assert!(code < NUM_BLOCK_LEN_SYMBOLS);
        assert!(extra < (1u32 << PREFIX_CODE_RANGES[code].1));
    }
}

#[test]
fn meta_block_lengths_use_the_narrowest_nibble_count() {
    assert_eq!(encode_mlen(1), (0, 16, 0));
    assert_eq!(encode_mlen(1 << 16), (0, 16, (1 << 16) - 1));
    assert_eq!(encode_mlen((1 << 16) + 1), (1, 20, 1 << 16));
    assert_eq!(encode_mlen(1 << 20), (1, 20, (1 << 20) - 1));
    assert_eq!(encode_mlen((1 << 20) + 1), (2, 24, 1 << 20));
    assert_eq!(encode_mlen(1 << 24), (2, 24, (1 << 24) - 1));
}

fn written(bits: impl FnOnce(&mut BitWriter<'_>)) -> (Vec<u8>, usize) {
    let mut storage = vec![0u8; 4096];
    let mut w = BitWriter::new(&mut storage, 0);
    bits(&mut w);
    let position = w.position();
    assert!(!w.overflowed());
    (storage, position)
}

#[test]
fn var_len_uint8_round_trips_its_range() {
    for n in 0usize..256 {
        let (_, position) = written(|w| store_var_len_uint8(n, w));
        if n == 0 {
            assert_eq!(position, 1);
        } else {
            let nbits = log2_floor_non_zero(n);
            assert_eq!(position, 1 + 3 + nbits as usize);
        }
    }
}

#[test]
fn block_type_codes_track_the_two_last_types() {
    let mut calculator = BlockTypeCodeCalculator::new();
    // The first switch to type 0 is "the second last type".
    assert_eq!(calculator.next(0), 0);
    // Type 1 follows type 0, so it is the "next type" code.
    assert_eq!(calculator.next(1), 1);
    // Back to 0: the second last type again.
    assert_eq!(calculator.next(0), 0);
    // A jump is spelled out as the type plus two.
    assert_eq!(calculator.next(5), 7);
}

#[test]
fn move_to_front_brings_the_used_index_forward() {
    let mut v = vec![0u8, 1, 2, 3];
    move_to_front(&mut v, 2);
    assert_eq!(v, vec![2, 0, 1, 3]);
    move_to_front(&mut v, 0);
    assert_eq!(v, vec![2, 0, 1, 3]);
}

#[test]
fn the_move_to_front_transform_rewards_repetition() {
    let mut output = Vec::new();
    move_to_front_transform(&[0, 0, 0, 1, 1, 0], &mut output);
    assert_eq!(output, vec![0, 0, 0, 1, 0, 1]);

    move_to_front_transform(&[], &mut output);
    assert_eq!(output, [] as [u32; 0]);
}

#[test]
fn zero_runs_are_replaced_by_prefix_codes() {
    let mut v = vec![0u32; 10];
    let (size, prefix) = run_length_code_zeros(&mut v, 6);
    assert_eq!(size, 1);
    assert_eq!(prefix, 3);
    assert_eq!(v[0] & 0x1FF, 3);
    assert_eq!(v[0] >> 9, 10 - 8);

    let mut v = vec![1u32, 0, 0, 2];
    let (size, prefix) = run_length_code_zeros(&mut v, 6);
    assert_eq!(prefix, 1);
    assert_eq!(size, 3);
    assert_eq!(v[0], 1 + prefix);
    assert_eq!(v[2], 2 + prefix);
}

#[test]
fn a_zero_run_longer_than_one_symbol_is_split() {
    // With a prefix of 2 one symbol covers at most 7 zeros (prefix 2 with
    // extra bits 3). Eight zeros take that symbol and then a run of one.
    let mut v = vec![u32::MAX; 4];
    assert_eq!(store_zero_run(&mut v, 0, 8, 2), 2);
    assert_eq!(v[..2], [2 + (3 << 9), 0]);
    // Seven fit one symbol.
    let mut v = vec![u32::MAX; 4];
    assert_eq!(store_zero_run(&mut v, 1, 7, 2), 2);
    assert_eq!(v[1], 2 + (3 << 9));
    // Twenty: two full symbols and a run of six (prefix 2, extra 2).
    let mut v = vec![u32::MAX; 4];
    assert_eq!(store_zero_run(&mut v, 0, 20, 2), 3);
    assert_eq!(v[..3], [2 + (3 << 9), 2 + (3 << 9), 2 + (2 << 9)]);
}

#[test]
fn a_trivial_context_map_has_the_reference_bits() {
    let store = |num_types: usize, context_bits: usize| {
        let mut arena = ContextMapArena::new();
        let mut tree = Vec::new();
        written(|w| store_trivial_context_map(&mut arena, num_types, context_bits, &mut tree, w))
    };
    // One type: only `num_types - 1` as a zero bit.
    let (bytes, position) = store(1, 6);
    assert_eq!(position, 1);
    assert_eq!(bytes[0], 0);
    // Several types: each block type maps its 2^bits contexts to its own
    // histogram through a run-length code.
    let (bytes, position) = store(3, 6);
    assert_eq!(
        position,
        PINNED_TRIVIAL_3_6.len() * 8 - PINNED_TRIVIAL_3_6_SPARE
    );
    assert_eq!(bytes[..PINNED_TRIVIAL_3_6.len()], PINNED_TRIVIAL_3_6);
}

#[test]
fn a_map_without_zeros_is_left_alone() {
    let mut v = vec![1u32, 2, 3];
    let (size, prefix) = run_length_code_zeros(&mut v, 6);
    assert_eq!(prefix, 0);
    assert_eq!(size, 3);
    assert_eq!(v, vec![1, 2, 3]);
}

#[test]
fn an_uncompressed_meta_block_carries_its_bytes_verbatim() {
    let payload: Vec<u8> = (0..300u32).map(|i| (i % 251) as u8).collect();
    let mut storage = vec![0u8; 4096];
    let mut w = BitWriter::new(&mut storage, 0);
    store_uncompressed_meta_block(
        false,
        Window {
            data: &payload,
            mask: usize::MAX,
        },
        0,
        payload.len(),
        &mut w,
    );
    assert!(!w.overflowed());
    let bytes = w.position() >> 3;
    assert!(bytes >= payload.len());
    // The payload appears byte aligned, after the header.
    let window = &storage[..bytes];
    assert!(
        window
            .windows(payload.len())
            .any(|slice| slice == payload.as_slice())
    );
}

#[test]
fn a_final_uncompressed_meta_block_is_followed_by_an_empty_one() {
    let payload = vec![7u8; 16];
    let mut storage = vec![0u8; 256];
    let mut w = BitWriter::new(&mut storage, 0);
    store_uncompressed_meta_block(
        true,
        Window {
            data: &payload,
            mask: usize::MAX,
        },
        0,
        payload.len(),
        &mut w,
    );
    assert_eq!(w.position() % 8, 0);
    assert!(!w.overflowed());
}

#[test]
fn an_uncompressed_meta_block_wraps_around_the_ring_buffer() {
    let mut ring = vec![0u8; 16];
    for (index, byte) in ring.iter_mut().enumerate() {
        *byte = index as u8;
    }
    let mut storage = vec![0u8; 256];
    let mut w = BitWriter::new(&mut storage, 0);
    // Start near the end of the window, so the copy has to split.
    store_uncompressed_meta_block(
        false,
        Window {
            data: &ring,
            mask: 15,
        },
        12,
        8,
        &mut w,
    );
    assert!(!w.overflowed());
    let bytes = w.position() >> 3;
    let window = &storage[..bytes];
    assert!(
        window
            .windows(8)
            .any(|slice| slice == [12u8, 13, 14, 15, 0, 1, 2, 3])
    );
}

#[test]
fn a_compressed_header_marks_the_last_block() {
    let (storage, position) = written(|w| store_compressed_meta_block_header(true, 100, w));
    // ISLAST, ISEMPTY, two nibble bits and sixteen length bits.
    assert_eq!(position, 1 + 1 + 2 + 16);
    assert_eq!(storage[0] & 1, 1);

    let (storage, position) = written(|w| store_compressed_meta_block_header(false, 100, w));
    // ISLAST, two nibble bits, sixteen length bits and ISUNCOMPRESSED.
    assert_eq!(position, 1 + 2 + 16 + 1);
    assert_eq!(storage[0] & 1, 0);
}

/// `StoreTrivialContextMap(3, 6)`, decoded by hand against RFC 7932: NTREES-1
/// = 2 (5 bits), RLEMAX present with value 5 (5 bits), a simple prefix code
/// over symbols 5, 0, 6, 7 with depths 1, 2, 3, 3 (17 bits), then for each
/// type its histogram symbol, the run-length symbol 5 and the five extra
/// bits 11111 (26 bits), and the inverse move-to-front bit.
const PINNED_TRIVIAL_3_6: [u8; 7] = [35, 117, 225, 207, 159, 127, 63];
/// Bits of the last byte of [`PINNED_TRIVIAL_3_6`] the map leaves unused.
const PINNED_TRIVIAL_3_6_SPARE: usize = 2;
