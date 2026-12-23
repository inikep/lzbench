// SPDX-License-Identifier: MIT
//! Unit tests for searching a whole block's matches.

use alloc::vec::Vec;

use super::*;
use crate::simd::Scalar;

#[test]
fn positions_too_short_to_hash_record_no_matches() {
    let data: Vec<u8> = b"abcdefg".iter().copied().cycle().take(1024).collect();
    let num_bytes = 32;
    let search = MatchSearch {
        ringbuffer: &data,
        ringbuffer_mask: 1023,
        position: 0,
        num_bytes,
        max_backward_limit: 1008,
        gap: 0,
        max_distance: 1 << 20,
        short_scan: 64,
        attached: None,
    };
    let mut matcher = BinaryTreeMatcher::new(10);
    matcher.prepare(false, 0);
    let mut workspace = ZopfliWorkspace::new(64);
    collect_all_matches::<_, false>(Scalar, &search, 325, &mut matcher, &mut workspace);
    let counts = &workspace.num_matches;
    assert_eq!(counts.len(), num_bytes);
    // The repeat is found while four bytes are left to hash.
    assert!(counts[num_bytes - HASH_TYPE_LENGTH] > 0);
    assert_eq!(&counts[num_bytes - 3..], &[0, 0, 0]);
}
