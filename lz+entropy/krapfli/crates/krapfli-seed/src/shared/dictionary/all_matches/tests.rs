// SPDX-License-Identifier: MIT
//! Tests of the all-matches dictionary search.

fn agreeing_lanes_vector<S: Simd>(simd: S, offset: usize, data: &[u8], case: Case) -> Option<u32> {
    let word = BUILTIN_WORDS.get(offset..)?.first_chunk::<32>()?;
    let data = data.first_chunk::<32>()?;
    let mut word = u8x32::load_array_ref(simd, word);
    if case != Case::Identity {
        // ASCII lowercase letters gain the uppercase bit; the lookup table
        // pairs the case transforms only with words this is exact for.
        let lowercase =
            word.simd_ge(u8x32::splat(simd, b'a')) & word.simd_le(u8x32::splat(simd, b'z'));
        let flip = if case == Case::UppercaseAll {
            u8x32::splat(simd, 32)
        } else {
            let mut first = [0u8; 32];
            first[0] = 32;
            u8x32::load_array(simd, first)
        };
        word ^= lowercase.select(flip, u8x32::splat(simd, 0));
    }
    Some(word.simd_eq(u8x32::load_array_ref(simd, data)).to_bitmask() as u32)
}

/// The SWAR `agreeing_lanes` agrees with mbrotli's vector form on every
/// byte value, case and alignment.
#[test]
fn swar_agreeing_lanes_matches_the_vector_form() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..20_000usize {
        let offset = (next() as usize) % (BUILTIN_WORDS.len() - 31);
        let mut data: Vec<u8> = BUILTIN_WORDS[offset..offset + 32].to_vec();
        for byte in &mut data {
            match next() % 6 {
                0 => *byte = next() as u8,
                1 => *byte ^= 0x20,
                _ => {}
            }
        }
        if round % 3 == 0 {
            for byte in &mut data {
                *byte = byte.to_ascii_uppercase();
            }
        }
        for case in [Case::Identity, Case::UppercaseFirst, Case::UppercaseAll] {
            assert_eq!(
                agreeing_lanes(crate::simd::Scalar, offset, &data, case),
                agreeing_lanes_vector(crate::simd::Scalar, offset, &data, case),
                "offset {offset} case {case:?}",
            );
        }
    }
    for byte in 0..=255u8 {
        let lower = lowercase_bits(u64::from(byte)) & 0x80 != 0;
        assert_eq!(lower, byte.is_ascii_lowercase(), "byte {byte}");
    }
}

use super::*;
use crate::simd::dispatch;
use alloc::vec::Vec;

/// Runs the search on the host's SIMD level and on the scalar fallback,
/// over `data` and over `data` followed by bytes past `max_length` (the
/// vector comparison engages only with 32 readable bytes), and returns
/// the table once every run has agreed on it.
fn search(
    data: &[u8],
    min_length: usize,
    max_length: usize,
) -> [u32; MAX_STATIC_DICTIONARY_MATCH_LEN + 1] {
    let mut padded = data[..max_length.min(data.len())].to_vec();
    while padded.len() < max_length + 40 {
        padded.extend_from_slice(b" ing the .com/ of ");
    }
    let mut tables = Vec::new();
    for level in crate::backend::Backend::levels() {
        for input in [data, &padded[..]] {
            let mut matches = [INVALID_MATCH; MAX_STATIC_DICTIONARY_MATCH_LEN + 1];
            dispatch!(level, simd => find_all(simd, input, min_length, max_length, &mut matches));
            tables.push(matches);
        }
    }
    for table in &tables[1..] {
        assert_eq!(*table, tables[0], "data {:?}", &data[..data.len().min(24)]);
    }
    tables[0]
}

/// Runs the search over `data`, returning the per-length match table.
fn find(data: &[u8]) -> [u32; MAX_STATIC_DICTIONARY_MATCH_LEN + 1] {
    search(data, 4, data.len())
}

/// Returns the lengths at which anything matched.
fn lengths(matches: &[u32; MAX_STATIC_DICTIONARY_MATCH_LEN + 1]) -> Vec<usize> {
    matches
        .iter()
        .enumerate()
        .filter(|&(_, &packed)| packed < INVALID_MATCH)
        .map(|(length, _)| length)
        .collect()
}

#[test]
fn the_lookup_tables_have_the_reference_shape() {
    assert_eq!(BUCKETS.len(), 2 * NUM_BUCKETS);
    assert_eq!(WORD_ITEMS.len(), 4 * NUM_ITEMS);
    // Entry zero is the sentinel an empty bucket points at.
    let head = item(0).expect("entry zero");
    assert_eq!((head.len, head.transform, head.idx), (0, 0, 0));
}

#[test]
fn every_word_entry_points_inside_the_dictionary() {
    for index in 1..NUM_ITEMS {
        let w = item(index).expect("entry in range");
        assert!(
            (4..=24).contains(&w.len),
            "entry {index} has length {}",
            w.len
        );
        assert!(
            w.idx < words_of_length(w.len),
            "entry {index} points past the words of its length"
        );
        assert!(word(w.len, w.idx).is_some(), "entry {index} has no bytes");
    }
}

#[test]
fn every_bucket_head_is_in_range() {
    for bucket in 0..NUM_BUCKETS {
        let chunk = [BUCKETS[2 * bucket], BUCKETS[2 * bucket + 1]];
        let head = usize::from(u16::from_le_bytes(chunk));
        assert!(head < NUM_ITEMS, "bucket {bucket} points at {head}");
    }
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn a_plain_dictionary_word_matches_at_its_own_length() {
    // "time" is the first four-letter word of the dictionary.
    let matches = find(b"time and again");
    assert!(
        matches[4] < INVALID_MATCH,
        "no four-byte match: {:?}",
        lengths(&matches)
    );
    // Word index zero, identity transform, so the code is the length.
    assert_eq!(matches[4] & 31, 4);
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn a_suffix_transform_extends_the_match_past_the_word() {
    // "time" followed by a space is the "" + IDENTITY + " " transform, so a
    // five-byte match exists that the bare word cannot give.
    let matches = find(b"time to go");
    assert!(matches[4] < INVALID_MATCH);
    assert!(
        matches[5] < INVALID_MATCH,
        "the trailing-space transform was missed: {:?}",
        lengths(&matches)
    );
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn an_uppercase_first_word_is_found() {
    // The dictionary holds "time" in lower case only; the uppercase-first
    // transform is what makes "Time" match.
    let matches = find(b"Time flies");
    assert!(
        matches[4] < INVALID_MATCH,
        "the uppercase transform was missed"
    );
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn an_omit_last_transform_shortens_a_longer_word() {
    // "download" with its last byte omitted is a seven-byte match, which
    // only the OMIT_LAST_1 transform can produce.
    let table = search(b"downloa!!!!!!!!", 4, 15);
    assert!(
        table[7] < INVALID_MATCH,
        "omit-last-1 was missed: {:?}",
        lengths(&table)
    );
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn a_space_prefixed_word_is_found() {
    let matches = find(b" the quick brown");
    assert!(
        lengths(&matches).iter().any(|&len| len >= 4),
        "no prefixed match: {:?}",
        lengths(&matches)
    );
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn a_binary_run_matches_the_words_the_reference_finds() {
    // The dictionary holds binary sequences as well as words, and an
    // ascending byte run is one of them. These are the exact matches
    // `BrotliFindAllStaticDictionaryMatches` reports for this input: one
    // eight-byte word plus its omit-last cuts, all with length code eight.
    let matches = find(&[0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09]);
    assert_eq!(lengths(&matches), vec![4, 5, 6, 7, 8]);
    let expected = [
        (4usize, 44014u32),
        (5, 24558),
        (6, 28654),
        (7, 13294),
        (8, 1006),
    ];
    for (length, distance) in expected {
        assert_eq!(matches[length] >> 5, distance, "length {length}");
        assert_eq!(matches[length] & 31, 8, "length {length}");
    }
}

#[test]
fn nothing_matches_bytes_no_word_starts_with() {
    let matches = find(&[0xF7, 0xE3, 0xD1, 0xC5, 0xB9, 0xAD, 0x9B, 0x8F, 0x83, 0xF1]);
    assert!(lengths(&matches).is_empty(), "{:?}", lengths(&matches));
}

#[test]
fn the_nearest_word_wins_at_a_given_length() {
    // `add_match` keeps the minimum packed value, so a second word at the
    // same length only replaces the first when it is nearer.
    let mut matches = [INVALID_MATCH; MAX_STATIC_DICTIONARY_MATCH_LEN + 1];
    add_match(500, 6, 6, &mut matches);
    add_match(100, 6, 6, &mut matches);
    assert_eq!(matches[6] >> 5, 100);
    add_match(900, 6, 6, &mut matches);
    assert_eq!(matches[6] >> 5, 100);
}

/// Runs the scalar search over `data` with a minimum length of four and
/// returns every `(length, distance, length code)` it recorded.
fn table(data: &[u8], max_length: usize) -> Vec<(usize, u32, u32)> {
    let mut matches = [INVALID_MATCH; MAX_STATIC_DICTIONARY_MATCH_LEN + 1];
    find_all(crate::simd::Scalar, data, 4, max_length, &mut matches);
    matches
        .iter()
        .enumerate()
        .filter(|&(_, &packed)| packed < INVALID_MATCH)
        .map(|(length, &packed)| (length, packed >> 5, packed & 31))
        .collect()
}

/// The distance of word `idx` of length four ("time" is index zero) under
/// `transform`: there are 1024 four-letter words.
const fn time_under(transform: u32) -> u32 {
    transform * 1024
}

#[test]
fn an_identity_suffix_is_recorded_once_the_input_is_long_enough() {
    // "time" + " " is transform 1, five bytes; it needs `l + 6 < max_length`.
    let found = table(b"time to go and so on and on", 27);
    assert!(found.contains(&(5, time_under(1), 4)), "{found:?}");
    // `="` after the word is transform 70.
    let found = table(b"time=\"x\" and then some more", 27);
    assert!(found.contains(&(6, time_under(70), 4)), "{found:?}");
}

#[test]
fn the_ing_transform_needs_a_byte_past_the_limit() {
    // "writ" + "ing " is omit-last-1 + "ing ", transform 49, eight bytes. It
    // is recorded only when `l + 2 < max_length`.
    let count = words_of_length(5);
    let write = (0..count)
        .find(|&idx| word(5, idx) == Some(&b"write"[..]))
        .expect("\"write\" is a dictionary word");
    let distance = u32::try_from(write + 49 * count).unwrap();
    let found = table(b"writing now", 11);
    assert!(found.contains(&(8, distance, 5)), "{found:?}");
    let found = table(b"writing ", 7);
    assert!(!found.iter().any(|&(length, ..)| length > 7), "{found:?}");
}

#[test]
fn the_prefix_transforms_apply_at_their_shortest_allowed_input() {
    // " " + word needs `max_length >= 5`, and the word itself must fit the
    // four bytes after the space.
    assert_eq!(table(b" time", 5), vec![(5, time_under(6), 4)]);
    // "\xC2\xA0" + word needs `max_length >= 6`.
    assert_eq!(table(b"\xC2\xA0time", 6), vec![(6, time_under(102), 4)]);
    // " the " + word needs `max_length >= 9`.
    let found = table(b" the time", 9);
    assert!(found.contains(&(9, time_under(41), 4)), "{found:?}");
}

#[test]
fn a_two_byte_prefix_needs_both_of_its_bytes() {
    // Either byte of the no-break space alone starts nothing.
    assert_eq!(table(b"x\xA0time and", 10), vec![]);
    assert_eq!(table(b"\xC2xtime and", 10), vec![]);
    // "e " + word + " " is seven bytes, so it does not fit in six.
    assert_eq!(table(b"e time ", 6), vec![]);
}

#[test]
fn the_of_suffixes_follow_only_the_and_need_room() {
    // ".com/" + word records transform 72 but never the " of " forms, which
    // belong to " the " alone.
    let found = table(b".com/time of the web", 20);
    assert!(found.contains(&(9, time_under(72), 4)), "{found:?}");
    assert!(!found.iter().any(|&(length, ..)| length == 13), "{found:?}");
    // " the time of " is thirteen bytes: one too many for a limit of 12.
    let found = table(b" the time of ", 12);
    assert!(!found.iter().any(|&(length, ..)| length > 12), "{found:?}");
    // " the time of the " is seventeen bytes: one too many for 16.
    let found = table(b" the time of the ", 16);
    assert!(!found.iter().any(|&(length, ..)| length > 16), "{found:?}");
}

#[test]
fn the_scalar_case_comparison_handles_each_transform() {
    // Fewer than 32 input bytes, so `is_match` takes its scalar path.
    let entry = |len, transform, idx| DictWord {
        len,
        transform,
        idx,
        last: true,
    };
    let simd = crate::simd::Scalar;
    let first = entry(4, TRANSFORM_UPPERCASE_FIRST, 0);
    assert!(is_match(simd, first, b"Time", 4));
    assert!(!is_match(simd, first, b"time", 4));
    assert!(!is_match(simd, first, b"TIME", 4));
    // The word has to fit: exactly `max_length` bytes is allowed.
    assert!(!is_match(simd, first, b"Time", 3));
    let all = entry(4, 44, 0);
    assert!(is_match(simd, all, b"TIME", 4));
    assert!(!is_match(simd, all, b"Time", 4));
    let plain = entry(4, 0, 0);
    assert!(is_match(simd, plain, b"time", 4));
    assert!(!is_match(simd, plain, b"time", 3));
    // A word with no letters is compared byte for byte even under the
    // all-caps transform.
    let binary: Vec<u8> = (0..8).collect();
    assert_eq!(word(8, 1006), Some(&binary[..]));
    assert!(is_match(simd, entry(8, 44, 1006), &binary, 8));
    assert!(!is_match(simd, entry(8, 44, 1006), &binary[1..], 8));
}
