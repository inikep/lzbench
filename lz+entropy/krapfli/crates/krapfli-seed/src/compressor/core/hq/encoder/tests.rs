// SPDX-License-Identifier: MIT
//! Unit tests for the streaming encoder's bookkeeping: buffer sizing, the
//! wrap test, and the meta-block limits.

use super::*;
use crate::compressor::config::EncoderConfig;

fn encoder() -> HqEncoder {
    HqEncoder::new(Backend, &EncoderConfig::default().lower(None)).unwrap()
}

#[test]
fn command_storage_is_reserved_exactly_as_the_reference_sizes_it() {
    let mut enc = encoder();
    // 4 bytes: room for 4 / 2 + 1 commands, plus 4 / 4 + 16 spare.
    enc.reserve_commands(4);
    assert_eq!(enc.commands.capacity(), 20);
    // 38 bytes need 38 / 2 + 1 = 20 commands: exactly what is there, so
    // nothing grows.
    enc.reserve_commands(38);
    assert_eq!(enc.commands.capacity(), 20);
    // One more command than that grows to the reference's size again.
    enc.reserve_commands(40);
    assert_eq!(enc.commands.capacity(), 21 + 10 + 16);
}

#[test]
fn a_large_enough_scratch_buffer_is_kept() {
    let mut enc = encoder();
    let size = 100;
    let reserve = size * 2 + OUTPUT_RESERVE_CONST + OUTPUT_SLACK;
    enc.reserve_storage(size).unwrap();
    assert_eq!(enc.storage.len(), reserve);
    // A buffer of exactly the needed size is not replaced: a byte the
    // encoder left there survives.
    enc.storage[reserve - 1] = 0xA5;
    enc.reserve_storage(size).unwrap();
    assert_eq!(enc.storage[reserve - 1], 0xA5);
    // A larger block gets a fresh buffer.
    enc.reserve_storage(size + 1).unwrap();
    assert_eq!(enc.storage.len(), reserve + 2);
    assert_eq!(enc.storage[reserve - 1], 0);
}

#[test]
fn only_a_backward_step_counts_as_a_wrap() {
    let mut enc = encoder();
    enc.last_processed_pos = 1000;
    enc.input_pos = 1000;
    assert!(!enc.update_last_processed_pos(), "no new input is no wrap");
    enc.input_pos = 2000;
    assert!(!enc.update_last_processed_pos());
    assert_eq!(enc.last_processed_pos, 2000);
    // Past 3 GiB positions wrap back into the 1 to 2 GiB half.
    enc.last_processed_pos = (3 << 30) - 1;
    enc.input_pos = 3 << 30;
    assert!(enc.update_last_processed_pos());
}

#[test]
fn an_empty_stream_never_builds_the_match_finder() {
    let mut enc = encoder();
    let out = enc.encode_block_with(&[], true, None).unwrap().to_vec();
    // The window bits for lgwin 22 followed by ISLAST and ISLASTEMPTY.
    assert_eq!(out, [0x3b]);
    assert!(!enc.is_prepared);
    assert!(enc.storage.len() <= OUTPUT_RESERVE_CONST + OUTPUT_SLACK);
}

#[test]
fn a_meta_block_at_its_literal_or_command_cap_is_written_now() {
    let mut enc = encoder();
    let cap = enc.params.max_metablock_size() / 8;
    assert!(enc.next_block_fits());
    enc.references.num_literals = cap - 1;
    assert!(enc.next_block_fits());
    enc.references.num_literals = cap;
    assert!(!enc.next_block_fits(), "literal cap");
    enc.references.num_literals = 0;
    enc.commands = alloc::vec![Command::insert_only(1); cap - 1];
    assert!(enc.next_block_fits());
    enc.commands.push(Command::insert_only(1));
    assert!(!enc.next_block_fits(), "command cap");
}

#[test]
fn context_bytes_are_only_taken_from_flushed_input() {
    let mut enc = encoder();
    enc.prev_byte = 7;
    enc.prev_byte2 = 9;
    // Nothing flushed yet: both context bytes stay.
    enc.finish_meta_block(0, false);
    assert_eq!((enc.prev_byte, enc.prev_byte2), (7, 9));
    // One byte flushed: only the nearer context byte is known.
    enc.copy_input_to_ring_buffer(b"z");
    enc.finish_meta_block(0, false);
    assert_eq!((enc.prev_byte, enc.prev_byte2), (b'z', 9));
}

#[test]
fn only_a_stream_that_is_its_first_and_last_block_gets_a_small_tree() {
    // Two links for each position the tree can store.
    let slots = |position, is_last| {
        let mut enc = encoder();
        enc.prepare_matcher(position, 100, is_last);
        enc.matcher.node_slots()
    };
    let window = 2 << encoder().params.lgwin;
    assert_eq!(slots(0, true), 200);
    assert_eq!(slots(0, false), window);
    assert_eq!(slots(1000, true), window);
}
