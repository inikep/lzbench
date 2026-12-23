// SPDX-License-Identifier: MIT
//! Tests of `encode_context_map`, checked by decoding its output with an
//! independent reader of RFC 7932 section 7.3.

use super::super::context_map::{ContextMap, ContextMapArena, encode_context_map};
use super::*;

/// Reads bits least significant first, as the Brotli format packs them.
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Reader<'_> {
    fn bit(&mut self) -> u32 {
        let bit = (self.bytes[self.position >> 3] >> (self.position & 7)) & 1;
        self.position += 1;
        u32::from(bit)
    }

    fn bits(&mut self, count: u32) -> u32 {
        (0..count).fold(0, |acc, i| acc | (self.bit() << i))
    }

    /// Section 9.2 variable length code for 1 to 256.
    fn var_len_uint8(&mut self) -> usize {
        if self.bit() == 0 {
            return 0;
        }
        let nbits = self.bits(3);
        if nbits == 0 {
            1
        } else {
            ((1 << nbits) + self.bits(nbits)) as usize
        }
    }

    /// Reads a simple prefix code (section 3.4) and returns `(symbol, length)`.
    fn simple_prefix_code(&mut self, alphabet_size: usize) -> Vec<(u32, u32)> {
        assert_eq!(
            self.bits(2),
            1,
            "the encoder under test emits only simple codes"
        );
        let count = self.bits(2) as usize + 1;
        let symbol_bits = usize::BITS - (alphabet_size - 1).leading_zeros();
        let symbols: Vec<u32> = (0..count).map(|_| self.bits(symbol_bits)).collect();
        let mut sorted = symbols.clone();
        sorted.sort_unstable();
        let lengths: Vec<u32> = match count {
            1 => vec![0],
            2 => vec![1, 1],
            3 => vec![1, 2, 2],
            _ if self.bit() == 0 => vec![2, 2, 2, 2],
            _ => vec![1, 2, 3, 3],
        };
        // Section 3.4: the first symbols keep their order for the longer
        // lengths only where lengths are equal; equal lengths sort ascending.
        let ordered: Vec<u32> = match count {
            3 => [vec![symbols[0]], sorted_without(&symbols, symbols[0])].concat(),
            4 if lengths[0] == 1 => {
                let tail = [symbols[2], symbols[3]];
                let mut tail = tail;
                tail.sort_unstable();
                vec![symbols[0], symbols[1], tail[0], tail[1]]
            }
            _ => sorted,
        };
        ordered.into_iter().zip(lengths).collect()
    }

    /// Reads one symbol of a canonical code given as `(symbol, length)`.
    fn symbol(&mut self, code: &[(u32, u32)]) -> u32 {
        if code.len() == 1 {
            return code[0].0;
        }
        let mut length_sorted = code.to_vec();
        length_sorted.sort_by_key(|&(symbol, length)| (length, symbol));
        let (mut next, mut previous) = (0u32, 0u32);
        let mut table = Vec::new();
        for &(symbol, length) in &length_sorted {
            next <<= length - previous;
            previous = length;
            table.push((symbol, length, next));
            next += 1;
        }
        let (mut value, mut seen) = (0u32, 0u32);
        loop {
            value = (value << 1) | self.bit();
            seen += 1;
            if let Some(&(symbol, _, _)) = table.iter().find(|e| e.1 == seen && e.2 == value) {
                return symbol;
            }
            assert!(seen < 16, "no code matched");
        }
    }
}

fn sorted_without(symbols: &[u32], skip: u32) -> Vec<u32> {
    let mut rest: Vec<u32> = symbols.iter().copied().filter(|&s| s != skip).collect();
    rest.sort_unstable();
    rest
}

/// Decodes a context map of `size` entries; returns it and the bits used.
fn decode(bytes: &[u8], size: usize) -> (usize, Vec<u32>, usize) {
    let mut r = Reader { bytes, position: 0 };
    let clusters = r.var_len_uint8() + 1;
    if clusters == 1 {
        return (1, vec![0; size], r.position);
    }
    let rle_max = if r.bit() == 1 { r.bits(4) + 1 } else { 0 };
    let code = r.simple_prefix_code(clusters + rle_max as usize);
    let mut map = Vec::new();
    while map.len() < size {
        let symbol = r.symbol(&code);
        if symbol == 0 {
            map.push(0);
        } else if symbol <= rle_max {
            let run = (1u32 << symbol) + r.bits(symbol);
            map.extend((0..run).map(|_| 0));
        } else {
            map.push(symbol - rle_max);
        }
    }
    assert_eq!(map.len(), size);
    if r.bit() == 1 {
        // Inverse move-to-front.
        let mut order: Vec<u32> = (0..256).collect();
        for value in &mut map {
            let index = *value as usize;
            *value = order[index];
            order[..=index].rotate_right(1);
        }
    }
    (clusters, map, r.position)
}

fn encode(map: &[u32], clusters: usize) -> (Vec<u8>, usize) {
    let mut arena = ContextMapArena::new();
    let mut tree = Vec::new();
    written(|w| encode_context_map(&mut arena, map, clusters, &mut tree, w))
}

fn assert_round_trip(map: &[u32], clusters: usize) -> usize {
    let (bytes, position) = encode(map, clusters);
    let (decoded_clusters, decoded, used) = decode(&bytes, map.len());
    assert_eq!(decoded_clusters, clusters);
    assert_eq!(decoded, map);
    assert_eq!(used, position, "the decoder must consume every written bit");
    position
}

#[test]
fn one_cluster_writes_only_the_cluster_count() {
    let (bytes, position) = encode(&[0, 0, 0, 0], 1);
    assert_eq!(position, 1);
    assert_eq!(bytes[0], 0);
}

#[test]
fn a_map_without_zero_runs_skips_the_run_length_flag() {
    // MTF gives 0,1 (no zero repeats), so RLEMAX is absent.
    let position = assert_round_trip(&[0, 1], 2);
    // NTREES-1 = 1 (1 + 3 bits), RLEMAX flag 0, simple code of two symbols
    // (2 + 2 + 1 + 1 bits), two one-bit symbols, inverse MTF flag.
    assert_eq!(position, 4 + 1 + 6 + 2 + 1);
}

#[test]
fn zero_runs_are_coded_with_run_length_symbols() {
    assert_round_trip(&[0, 0, 0, 0, 1, 1, 0, 0], 2);
    assert_round_trip(&[1, 1, 1, 1, 1, 1, 1, 0, 0, 1], 2);
    assert_round_trip(&[0, 1, 0, 1, 0, 1], 2);
}

#[test]
fn three_clusters_use_move_to_front_indices() {
    assert_round_trip(&[2, 2, 2, 0, 0, 1, 1, 1, 1], 3);
    assert_round_trip(&[0, 1, 2, 0, 1, 2], 3);
}

#[test]
fn a_run_longer_than_the_maximum_prefix_is_split() {
    // 130 zeros: the prefix is capped at 6, so one symbol covers 127 zeros
    // and a second covers the remaining 3.
    let mut map = vec![0u32; 130];
    map.push(1);
    assert_round_trip(&map, 2);
}

#[test]
fn the_pinned_context_map_bits_match_the_rfc_layout() {
    // Map 0,0,0,0,1,1,0,0 with two clusters: MTF gives 0,0,0,0,1,0,0,0. The
    // longest zero run is 4, so the prefix is 2 and RLEMAX-1 is 1. The
    // alphabet has 2 + 2 symbols.
    let (bytes, position) = encode(&[0, 0, 0, 0, 1, 1, 0, 0], 2);
    let (_, decoded, used) = decode(&bytes, 8);
    assert_eq!(decoded, [0, 0, 0, 0, 1, 1, 0, 0]);
    assert_eq!(used, position);
    // First bits, least significant first: NTREES-1 = 1 is `1` then `000`;
    // the RLEMAX flag is 1; RLEMAX-1 = 1 starts with a 1 bit and then zeros.
    assert_eq!(bytes[0] & 0x3F, 0b11_0001);
}

#[test]
fn storing_dispatches_on_whether_the_map_is_empty() {
    let mut tree = Vec::new();
    let mut arena = ContextMapArena::new();
    let (trivial, trivial_position) = written(|w| {
        arena.store(ContextMap { map: &[], bits: 6 }, 3, &mut tree, w);
    });
    assert_eq!(
        trivial_position,
        PINNED_TRIVIAL_3_6.len() * 8 - PINNED_TRIVIAL_3_6_SPARE
    );
    assert_eq!(trivial[..PINNED_TRIVIAL_3_6.len()], PINNED_TRIVIAL_3_6);

    let map = [0u32, 1, 1, 0];
    let (stored, stored_position) = written(|w| {
        arena.store(ContextMap { map: &map, bits: 2 }, 2, &mut tree, w);
    });
    let (direct, direct_position) = encode(&map, 2);
    assert_eq!(stored_position, direct_position);
    assert_eq!(stored, direct);
}
