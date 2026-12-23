// SPDX-License-Identifier: MIT
//! Slice access that cannot panic.
//!
//! The adopted encoder indexes slices wherever the C reference indexes
//! arrays. These helpers give the same value whenever the index is in bounds,
//! which the encoder's invariants guarantee
//! (`docs/development/SEED_ENCODER_AUDIT.md`). When an index is out of bounds
//! they do the nearest harmless thing instead of panicking: a read gives the
//! type's default value, a write does nothing, and a sub-slice is empty. The
//! differential tests against the C encoder would show any change in output,
//! and krapfli verifies every seed stream by decoding it before using it.

use core::ops::Range;

/// `slice[index]`, or the default value when `index` is out of bounds.
#[inline]
pub(crate) fn at<T: Copy + Default>(slice: &[T], index: usize) -> T {
    slice.get(index).copied().unwrap_or_default()
}

/// `slice[index] = value`; does nothing when `index` is out of bounds.
#[inline]
pub(crate) fn set<T>(slice: &mut [T], index: usize, value: T) {
    if let Some(slot) = slice.get_mut(index) {
        *slot = value;
    }
}

/// `&slice[range]`, or an empty slice when `range` is out of bounds.
#[inline]
pub(crate) fn sub<T>(slice: &[T], range: Range<usize>) -> &[T] {
    slice.get(range).unwrap_or(&[])
}

/// `&mut slice[range]`, or an empty slice when `range` is out of bounds.
#[inline]
pub(crate) fn sub_mut<T>(slice: &mut [T], range: Range<usize>) -> &mut [T] {
    slice.get_mut(range).unwrap_or(&mut [])
}

/// `&slice[start..]`, or an empty slice when `start` is past the end.
#[inline]
pub(crate) fn tail<T>(slice: &[T], start: usize) -> &[T] {
    slice.get(start..).unwrap_or(&[])
}

/// `&mut slice[start..]`, or an empty slice when `start` is past the end.
#[inline]
pub(crate) fn tail_mut<T>(slice: &mut [T], start: usize) -> &mut [T] {
    slice.get_mut(start..).unwrap_or(&mut [])
}

/// `&slice[..end]`, or an empty slice when `end` is past the end.
#[inline]
pub(crate) fn head<T>(slice: &[T], end: usize) -> &[T] {
    slice.get(..end).unwrap_or(&[])
}

/// `&mut slice[..end]`, or an empty slice when `end` is past the end.
#[inline]
pub(crate) fn head_mut<T>(slice: &mut [T], end: usize) -> &mut [T] {
    slice.get_mut(..end).unwrap_or(&mut [])
}

#[cfg(test)]
mod tests {
    use super::{at, head, head_mut, set, sub, sub_mut, tail, tail_mut};

    #[test]
    fn reads_match_indexing_in_bounds_and_default_outside() {
        let data = [7u8, 8, 9];
        assert_eq!(at(&data, 0), 7);
        assert_eq!(at(&data, 2), 9);
        assert_eq!(at(&data, 3), 0);
        assert_eq!(at(&data, usize::MAX), 0);
    }

    #[test]
    fn writes_land_in_bounds_and_are_dropped_outside() {
        let mut data = [1u16, 2, 3];
        set(&mut data, 1, 20);
        set(&mut data, 3, 99);
        assert_eq!(data, [1, 20, 3]);
    }

    #[test]
    fn sub_slices_match_ranges_in_bounds_and_are_empty_outside() {
        let mut data = [1u8, 2, 3, 4];
        assert_eq!(sub(&data, 1..3), &[2, 3]);
        assert_eq!(sub(&data, 4..4), &[] as &[u8]);
        assert_eq!(sub(&data, 3..5), &[] as &[u8]);
        assert_eq!(tail(&data, 2), &[3, 4]);
        assert_eq!(tail(&data, 5), &[] as &[u8]);
        assert_eq!(head(&data, 2), &[1, 2]);
        assert_eq!(head(&data, 5), &[] as &[u8]);
        sub_mut(&mut data, 0..2).fill(9);
        tail_mut(&mut data, 3).fill(8);
        head_mut(&mut data, 9).fill(7);
        sub_mut(&mut data, 2..9).fill(7);
        tail_mut(&mut data, 5).fill(7);
        assert_eq!(data, [9, 9, 3, 8]);
        head_mut(&mut data, 1).fill(0);
        assert_eq!(data, [0, 9, 3, 8]);
    }
}
