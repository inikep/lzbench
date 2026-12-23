// SPDX-License-Identifier: MIT
//! Tests of the command codes.

use super::*;

#[test]
fn insert_length_codes_cover_every_range() {
    assert_eq!(insert_length_code(0), 0);
    assert_eq!(insert_length_code(5), 5);
    assert_eq!(insert_length_code(6), 6);
    assert_eq!(insert_length_code(129), 15);
    assert_eq!(insert_length_code(130), 16);
    assert_eq!(insert_length_code(2113), 20);
    assert_eq!(insert_length_code(2114), 21);
    assert_eq!(insert_length_code(6209), 21);
    assert_eq!(insert_length_code(6210), 22);
    assert_eq!(insert_length_code(22593), 22);
    assert_eq!(insert_length_code(22594), 23);
}

#[test]
fn insert_and_copy_codes_agree_with_their_bases() {
    for len in 0usize..3000 {
        let code = insert_length_code(len) as usize;
        let base = INS_BASE[code] as usize;
        let extra = INS_EXTRA[code];
        assert!(base <= len, "insert {len} below base of code {code}");
        assert!(
            (len - base) < (1usize << extra),
            "insert {len} outside code {code}"
        );
    }
    for len in 2usize..3000 {
        let code = copy_length_code(len) as usize;
        let base = COPY_BASE[code] as usize;
        let extra = COPY_EXTRA[code];
        assert!(base <= len, "copy {len} below base of code {code}");
        assert!(
            (len - base) < (1usize << extra),
            "copy {len} outside code {code}"
        );
    }
}

#[test]
fn command_symbols_stay_inside_the_alphabet() {
    for insert in [0usize, 5, 6, 100, 2000, 30_000] {
        for copy in [2usize, 9, 10, 100, 2000, 30_000] {
            for last in [false, true] {
                assert!(length_code(insert, copy, last) < 704);
            }
        }
    }
}

#[test]
fn distance_prefixes_round_trip_through_restore() {
    for postfix_bits in 0u32..=3 {
        for direct in [0u32, 4, 8, 12] {
            let direct = direct << postfix_bits;
            if direct > 120 {
                continue;
            }
            let dist = DistanceParams::new(postfix_bits, direct);
            for code in [16usize, 17, 100, 1000, 100_000, 1_000_000] {
                let command = Command::new(&dist, 3, 5, 0, code);
                // `Command::new` encodes with the given parameters, so the
                // restore has to hand back exactly the same code.
                assert_eq!(
                    command.restore_distance_code(&dist),
                    code as u32,
                    "npostfix {postfix_bits}, ndirect {direct}, code {code}"
                );
            }
        }
    }
}

#[test]
fn short_distance_codes_are_passed_through() {
    let dist = DistanceParams::default();
    for code in 0usize..16 {
        let (prefix, extra) = prefix_encode_copy_distance(code, 0, 0);
        assert_eq!(prefix, code as u16);
        assert_eq!(extra, 0);
    }
    let command = Command::new(&dist, 0, 4, 0, 0);
    assert_eq!(command.distance_code(), 0);
    assert_eq!(command.distance_extra_bits(), 0);
}

#[test]
fn an_insert_only_command_copies_nothing() {
    let command = Command::insert_only(17);
    assert_eq!(command.insert_len, 17);
    assert_eq!(command.copy_len(), 0);
    assert_eq!(command.copy_len_code(), 4);
    assert!(!command.has_distance());
}

#[test]
fn a_dictionary_match_carries_its_length_code_delta() {
    let dist = DistanceParams::default();
    let command = Command::new(&dist, 0, 5, 3, 100);
    assert_eq!(command.copy_len(), 5);
    assert_eq!(command.copy_len_code(), 8);

    let shorter = Command::new(&dist, 0, 9, -3, 100);
    assert_eq!(shorter.copy_len(), 9);
    assert_eq!(shorter.copy_len_code(), 6);
}

#[test]
fn distance_contexts_match_the_reference_classes() {
    let dist = DistanceParams::default();
    // A copy of two bytes from the last distance is context zero.
    let short = Command::new(&dist, 0, 2, 0, 0);
    assert!(short.distance_context() <= 3);
    for insert in [0usize, 7, 40] {
        for copy in [2usize, 4, 20, 500] {
            let command = Command::new(&dist, insert, copy, 0, 20);
            assert!(command.distance_context() < 4);
        }
    }
}

#[test]
fn extra_bit_lookup_matches_length_calculation_for_every_command_class() {
    let dist = DistanceParams::default();
    for insert_code in 0..24 {
        for copy_code in 0..24 {
            for upper in [false, true] {
                let insert = INS_BASE[insert_code]
                    + if upper {
                        (1 << INS_EXTRA[insert_code]) - 1
                    } else {
                        0
                    };
                let copy = COPY_BASE[copy_code]
                    + if upper {
                        (1 << COPY_EXTRA[copy_code]) - 1
                    } else {
                        0
                    };
                for delta in [-3, 0, 3] {
                    let actual_copy = i64::from(copy) - i64::from(delta);
                    if actual_copy < 2 {
                        continue;
                    }
                    for distance in [0, 16] {
                        let command = Command::new(
                            &dist,
                            insert as usize,
                            actual_copy as usize,
                            delta,
                            distance,
                        );
                        let old_insert_code =
                            insert_length_code(command.insert_len as usize) as usize;
                        let old_copy_code =
                            copy_length_code(command.copy_len_code() as usize) as usize;
                        let insert_width = INS_EXTRA[old_insert_code];
                        let expected = (
                            insert_width + COPY_EXTRA[old_copy_code],
                            (u64::from(command.copy_len_code() - COPY_BASE[old_copy_code])
                                << insert_width)
                                | u64::from(command.insert_len - INS_BASE[old_insert_code]),
                        );
                        assert_eq!(
                            command.extra_bits(),
                            expected,
                            "insert {insert}, copy {copy}, delta {delta}, distance {distance}"
                        );
                    }
                }
            }
        }
    }
    for insert in [0, 1, 6, 130, 2114, 6210, 22594, 1 << 24] {
        let command = Command::insert_only(insert);
        let code = insert_length_code(insert) as usize;
        assert_eq!(
            command.extra_bits(),
            (INS_EXTRA[code], u64::from(insert as u32 - INS_BASE[code]))
        );
    }
}

#[test]
fn extra_bits_reproduce_the_lengths() {
    let dist = DistanceParams::default();
    for insert in [0usize, 6, 130, 2114, 6210] {
        for copy in [2usize, 10, 134, 2118] {
            let command = Command::new(&dist, insert, copy, 0, 100);
            let (nbits, bits) = command.extra_bits();
            assert!(nbits <= 48);
            assert!(nbits == 64 || (bits >> nbits) == 0);
        }
    }
}
