// SPDX-License-Identifier: MIT
//! Tests of the prefix-code construction.

use super::*;

fn depths_for(histogram: &[u32], limit: i32) -> Vec<u8> {
    let mut tree = vec![HuffmanNode::default(); tree_capacity(histogram.len())];
    let mut depth = vec![0u8; histogram.len()];
    create_huffman_tree(histogram, histogram.len(), limit, &mut tree, &mut depth);
    depth
}

fn kraft_sum(depth: &[u8]) -> f64 {
    depth
        .iter()
        .filter(|&&d| d != 0)
        .map(|&d| 0.5f64.powi(i32::from(d)))
        .sum()
}

fn reference_merge_nodes(tree: &mut [HuffmanNode], n: usize) -> usize {
    tree[n] = HuffmanNode::SENTINEL;
    tree[n + 1] = HuffmanNode::SENTINEL;

    let mut i = 0usize;
    let mut j = n + 1;
    for k in (1..n).rev() {
        let left = if tree[i].total_count <= tree[j].total_count {
            let index = i;
            i += 1;
            index
        } else {
            let index = j;
            j += 1;
            index
        };
        let right = if tree[i].total_count <= tree[j].total_count {
            let index = i;
            i += 1;
            index
        } else {
            let index = j;
            j += 1;
            index
        };
        let parent = 2 * n - k;
        tree[parent] = HuffmanNode {
            // Wrapping matches the reference, which relies on unsigned
            // wraparound for histograms that saturate a 32-bit counter.
            total_count: tree[left].total_count.wrapping_add(tree[right].total_count),
            index_left: left as i16,
            index_right_or_value: right as i16,
        };
        tree[parent + 1] = HuffmanNode::SENTINEL;
    }
    2 * n - 1
}

#[test]
fn cached_merge_counts_match_reference_ties_wraps_and_unused_suffix() {
    let populations: &[usize] = if cfg!(miri) {
        &[2, 3, 4, 16, 32]
    } else {
        &[2, 3, 4, 16, 32, 128, 704]
    };
    for &count in populations {
        for pattern in 0..3 {
            let mut leaves: Vec<HuffmanNode> = (0..count)
                .map(|index| {
                    let weight = match pattern {
                        0 => 7,
                        1 => (index * 17 % 29 + 1) as u32,
                        _ => u32::MAX - (index % 5) as u32,
                    };
                    HuffmanNode::leaf(weight, index as i16)
                })
                .collect();
            leaves.sort_by_key(|node| node.total_count);
            let untouched = HuffmanNode::leaf(777, -7);
            let mut expected = vec![untouched; tree_capacity(count) + 4];
            expected[..count].copy_from_slice(&leaves);
            let mut actual = expected.clone();
            let expected_root = reference_merge_nodes(&mut expected, count);
            let actual_root = merge_nodes(&mut actual, count);
            assert_eq!(
                actual_root, expected_root,
                "count {count}, pattern {pattern}"
            );
            assert_eq!(actual, expected, "count {count}, pattern {pattern}");
            assert!(
                actual[tree_capacity(count)..]
                    .iter()
                    .all(|&node| node == untouched)
            );
        }
    }
}

#[test]
fn tree_capacity_matches_the_reference_requirement() {
    assert_eq!(tree_capacity(256), 513);
    assert_eq!(tree_capacity(704), 1409);
}

#[test]
fn single_symbol_histogram_gets_depth_one() {
    let depth = depths_for(&[0, 5, 0, 0], 15);
    assert_eq!(depth, vec![0, 1, 0, 0]);
}

#[test]
fn balanced_histogram_produces_a_complete_code() {
    let depth = depths_for(&[1, 1, 1, 1], 15);
    assert_eq!(depth, vec![2, 2, 2, 2]);
    assert!((kraft_sum(&depth) - 1.0).abs() < 1e-9);
}

#[test]
fn skewed_histogram_stays_within_the_depth_limit() {
    let mut histogram = [0u32; 64];
    for (i, slot) in histogram.iter_mut().enumerate() {
        *slot = 1u32 << (i.min(20) as u32);
    }
    let depth = depths_for(&histogram, 15);
    assert!(depth.iter().all(|&d| d <= 15));
    assert!(kraft_sum(&depth) <= 1.0 + 1e-9);
}

#[test]
fn depth_assignment_is_deterministic() {
    let histogram = [3u32, 1, 4, 1, 5, 9, 2, 6];
    assert_eq!(depths_for(&histogram, 15), depths_for(&histogram, 15));
}

#[test]
fn ties_break_by_descending_symbol_index() {
    let low = HuffmanNode::leaf(5, 1);
    let high = HuffmanNode::leaf(5, 3);
    assert!(precedes::<true>(high, low));
    assert!(!precedes::<true>(low, high));
    // The fast literal builder compares counts only, so equal counts never
    // reorder there.
    assert!(!precedes::<false>(low, high));
    assert!(!precedes::<false>(high, low));
}

#[test]
fn depths_match_the_reference_for_a_small_histogram() {
    assert_eq!(depths_for(&[1, 1, 2], 15), vec![2, 2, 1]);
    assert_eq!(depths_for(&[2, 1, 1], 15), vec![1, 2, 2]);
}

#[test]
fn sorting_handles_the_insertion_and_shell_paths() {
    for n in [0usize, 1, 2, 12, 13, 56, 57, 200] {
        let mut items: Vec<HuffmanNode> = (0..n)
            .map(|i| HuffmanNode::leaf(((n - i) % 17) as u32, i as i16))
            .collect();
        sort_items::<true>(&mut items, n);
        for pair in items.windows(2) {
            assert!(!precedes::<true>(pair[1], pair[0]));
        }
    }
}

/// The reference's leaf order: used symbols listed by descending index,
/// then `SortHuffmanTreeItems`.
fn reference_leaves(data: &[u32], count_limit: u32) -> Vec<HuffmanNode> {
    let mut leaves: Vec<HuffmanNode> = (0..data.len())
        .rev()
        .filter(|&i| data[i] != 0)
        .map(|i| HuffmanNode::leaf(data[i].max(count_limit), i as i16))
        .collect();
    let n = leaves.len();
    sort_items::<true>(&mut leaves, n);
    leaves
}

#[test]
fn count_buckets_are_exact_below_the_cutoff_and_powers_of_two_above() {
    assert_eq!(count_bucket(1), 1);
    assert_eq!(count_bucket(63), 63);
    assert_eq!(count_bucket(64), 64);
    assert_eq!(count_bucket(127), 64);
    assert_eq!(count_bucket(128), 65);
    assert_eq!(count_bucket(u32::MAX), COUNT_BUCKETS - 1);
}

#[test]
fn bucket_sort_orders_leaves_like_the_reference_shell_sort() {
    let mut state = 0x9E37_79B9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let boundaries = [0, 1, 63, 64, 65, 127, 128, 129, 1 << 20, u32::MAX];
    for length in [1usize, 2, 12, 13, 14, 56, 57, 64, 256, 704] {
        for shape in 0..6 {
            let data: Vec<u32> = (0..length)
                .map(|_| {
                    let r = next();
                    match shape {
                        0 => r % 4,
                        1 => r % 200,
                        2 => r >> (r % 32),
                        3 => 7,
                        4 => boundaries[r as usize % boundaries.len()],
                        _ => (r % 3) * (r >> 24),
                    }
                })
                .collect();
            for count_limit in [1u32, 2, 64, 1 << 20] {
                let mut tree = Vec::new();
                let (nodes, n) = sort_leaves(&data, length, count_limit, &mut tree);
                assert_eq!(
                    &nodes[..n],
                    reference_leaves(&data, count_limit).as_slice(),
                    "length {length}, shape {shape}, count limit {count_limit}"
                );
            }
        }
    }
}

#[test]
fn reverse_bits_reverses_each_supported_width() {
    assert_eq!(reverse_bits(1, 0b1), 0b1);
    assert_eq!(reverse_bits(2, 0b10), 0b01);
    assert_eq!(reverse_bits(4, 0b1000), 0b0001);
    assert_eq!(reverse_bits(5, 0b10000), 0b00001);
    assert_eq!(reverse_bits(8, 0b1010_0000), 0b0000_0101);
    assert_eq!(reverse_bits(15, 0b100_0000_0000_0000), 1);
}

#[test]
fn canonical_symbols_follow_the_reference_layout() {
    let depth = [2u8, 2, 2, 2];
    let mut bits = [0u16; 4];
    convert_bit_depths_to_symbols(&depth, 4, &mut bits);
    assert_eq!(bits, [0b00, 0b10, 0b01, 0b11]);
}

#[test]
fn unused_symbols_keep_a_zero_bit_pattern() {
    let depth = [0u8, 1, 0, 1];
    let mut bits = [0xFFFFu16; 4];
    convert_bit_depths_to_symbols(&depth, 4, &mut bits);
    assert_eq!(bits[0], 0xFFFF);
    assert_eq!(bits[2], 0xFFFF);
    assert_eq!(bits[1], 0);
    assert_eq!(bits[3], 1);
}

#[test]
fn the_sentinel_is_the_references_empty_node() {
    // `InitHuffmanTree(&sentinel, BROTLI_UINT32_MAX, -1, -1)`.
    let sentinel = HuffmanNode::default();
    assert_eq!(sentinel.total_count, u32::MAX);
    assert_eq!(sentinel.index_left, -1);
    assert_eq!(sentinel.index_right_or_value, -1);
}

#[test]
fn more_used_symbols_than_an_alphabet_still_get_canonical_codes() {
    // 1024 symbols of depth ten fill the code exactly, so symbol `i` gets
    // code `i`, stored bit-reversed. Past 704 used symbols the conversion
    // falls back to walking every depth.
    let depth = vec![10u8; 1024];
    let mut bits = vec![0u16; 1024];
    convert_bit_depths_to_symbols(&depth, 1024, &mut bits);
    for (i, &code) in bits.iter().enumerate() {
        let i = u16::try_from(i).unwrap();
        assert_eq!(code, i.reverse_bits() >> 6, "symbol {i}");
    }
    // An unused symbol among them is skipped and keeps its pattern.
    let mut depth = vec![10u8; 1024];
    depth[3] = 0;
    let mut bits = vec![0xFFFFu16; 1024];
    convert_bit_depths_to_symbols(&depth, 1024, &mut bits);
    assert_eq!(bits[3], 0xFFFF);
    assert_eq!(bits[4], 3u16.reverse_bits() >> 6);
}
