// SPDX-License-Identifier: MIT
//! Checked replacements for standard library calls that can panic or abort,
//! which the workspace `clippy.toml` disallows (`disallowed-methods` and
//! `disallowed-macros`, see `docs/QUALITY_BASELINE.md`).
//!
//! Allocation helpers report failure as [`Error::AllocationFailed`] instead
//! of aborting. The few disallowed calls that remain live in this module
//! only, each behind a check (or a type) that rules out its panic condition,
//! with the reason in its `#[allow]`.

use core::cmp::Ordering;
use core::iter::StepBy;
use core::num::NonZeroUsize;
use core::slice::{Chunks, ChunksExact, ChunksExactMut, ChunksMut};

use crate::Error;

/// `len` copies of `value`: the fallible form of `vec![value; len]`.
///
/// Returns [`Error::AllocationFailed`] if the allocation fails (including
/// capacity overflow).
pub(crate) fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed)?;
    v.resize(len, value);
    Ok(v)
}

/// An empty vector with room for `capacity` items: the non-aborting form of
/// `Vec::with_capacity`.
///
/// The capacity is only a hint. If it cannot be reserved, the vector starts
/// without capacity and grows as items are pushed.
pub(crate) fn with_capacity<T>(capacity: usize) -> Vec<T> {
    let mut v = Vec::new();
    // On failure `v` is unchanged (empty, no capacity), which is the fallback.
    v.try_reserve_exact(capacity).ok();
    v
}

/// Copies `src` into `dst`: the checked form of `slice::copy_from_slice`.
///
/// Returns `None`, copying nothing, if the lengths differ.
pub(crate) fn copy_exact<T: Copy>(dst: &mut [T], src: &[T]) -> Option<()> {
    if dst.len() != src.len() {
        return None;
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "the lengths were just checked to be equal, so the copy cannot panic"
    )]
    dst.copy_from_slice(src);
    Some(())
}

/// Inserts `value` at `index` (shifting later items up).
///
/// Leaves `v` unchanged and returns [`Error::InvariantViolated`] if
/// `index > v.len()`, or [`Error::AllocationFailed`] if it cannot grow.
pub(crate) fn insert<T>(v: &mut Vec<T>, index: usize, value: T) -> Result<(), Error> {
    if index > v.len() {
        return Err(Error::InvariantViolated("insert index out of range"));
    }
    v.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
    #[allow(
        clippy::disallowed_methods,
        reason = "`index <= len` was just checked and room for one item is reserved, so \
                  `insert` can neither panic nor allocate"
    )]
    v.insert(index, value);
    Ok(())
}

/// Rotates `items` right by one (the last item moves to the front).
pub(crate) fn rotate_right_one<T>(items: &mut [T]) {
    if items.is_empty() {
        return;
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "the slice is non-empty, so rotating it by one cannot panic"
    )]
    items.rotate_right(1);
}

/// `ceil(bits / 8)`, the bytes needed for `bits` bits: the non-panicking
/// form of `bits.div_ceil(8)`, exact for every `u64`.
pub(crate) fn bytes_for_bits(bits: u64) -> u64 {
    bits.wrapping_shr(3)
        .saturating_add(u64::from(bits & 7 != 0))
}

/// `ceil(a / b)`, or 0 when `b` is 0: the non-panicking form of
/// `usize::div_ceil` (which also cannot overflow here).
pub(crate) fn div_ceil(a: usize, b: usize) -> usize {
    let q = a.checked_div(b).unwrap_or(0);
    let r = a.checked_rem(b).unwrap_or(0);
    q.saturating_add(usize::from(r != 0))
}

/// The size as a `NonZeroUsize`; a zero size maps to `None`.
fn nonzero(size: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(size)
}

/// `data` in chunks of `size` items (the last may be shorter): `slice::chunks`
/// where a zero size yields no chunks instead of panicking.
pub(crate) fn chunks<T>(data: &[T], size: usize) -> Chunks<'_, T> {
    let (data, size) = nonzero(size).map_or((&[][..], 1), |n| (data, n.get()));
    #[allow(
        clippy::disallowed_methods,
        reason = "`size` is nonzero (a zero size was replaced by an empty slice and size 1)"
    )]
    data.chunks(size)
}

/// `slice::chunks_mut` where a zero size yields no chunks instead of panicking.
pub(crate) fn chunks_mut<T>(data: &mut [T], size: usize) -> ChunksMut<'_, T> {
    let (data, size) = nonzero(size).map_or((&mut [][..], 1), |n| (data, n.get()));
    #[allow(
        clippy::disallowed_methods,
        reason = "`size` is nonzero (a zero size was replaced by an empty slice and size 1)"
    )]
    data.chunks_mut(size)
}

/// `slice::chunks_exact` where a zero size yields no chunks instead of panicking.
pub(crate) fn chunks_exact<T>(data: &[T], size: usize) -> ChunksExact<'_, T> {
    let (data, size) = nonzero(size).map_or((&[][..], 1), |n| (data, n.get()));
    #[allow(
        clippy::disallowed_methods,
        reason = "`size` is nonzero (a zero size was replaced by an empty slice and size 1)"
    )]
    data.chunks_exact(size)
}

/// `slice::chunks_exact_mut` where a zero size yields no chunks instead of panicking.
pub(crate) fn chunks_exact_mut<T>(data: &mut [T], size: usize) -> ChunksExactMut<'_, T> {
    let (data, size) = nonzero(size).map_or((&mut [][..], 1), |n| (data, n.get()));
    #[allow(
        clippy::disallowed_methods,
        reason = "`size` is nonzero (a zero size was replaced by an empty slice and size 1)"
    )]
    data.chunks_exact_mut(size)
}

/// `iter.step_by(step)` where a step of 0 is treated as 1 instead of panicking.
pub(crate) fn step_by<I: Iterator>(iter: I, step: usize) -> StepBy<I> {
    #[allow(
        clippy::disallowed_methods,
        reason = "the step is raised to at least 1, so `step_by` cannot panic"
    )]
    iter.step_by(step.max(1))
}

/// Unstable sort with a caller-supplied comparator.
///
/// The comparators passed here order integers, byte slices, and tuples of
/// them, which are total orders; the standard sorts panic only when the
/// comparator is not total.
pub(crate) fn sort_unstable_by_total<T>(items: &mut [T], cmp: impl FnMut(&T, &T) -> Ordering) {
    #[allow(
        clippy::disallowed_methods,
        reason = "the sort panics only if the comparator is not a total order; callers pass \
                  comparators built from `Ord` on integers and byte slices"
    )]
    items.sort_unstable_by(cmp);
}

/// Stable sort with a caller-supplied comparator; see [`sort_unstable_by_total`].
pub(crate) fn sort_by_total<T>(items: &mut [T], cmp: impl FnMut(&T, &T) -> Ordering) {
    #[allow(
        clippy::disallowed_methods,
        reason = "the sort panics only if the comparator is not a total order; callers pass \
                  comparators built from `Ord` or `f64::total_cmp`"
    )]
    items.sort_by(cmp);
}

/// Sum of `iter` as `u64`, or `None` on overflow: the checked form of `Iterator::sum`.
pub(crate) fn sum_u64(mut iter: impl Iterator<Item = u64>) -> Option<u64> {
    iter.try_fold(0u64, u64::checked_add)
}

/// Sum of `iter` as `u64`, saturating at `u64::MAX`: for counts whose true
/// sum cannot reach that bound.
pub(crate) fn sum_u64_saturating(iter: impl Iterator<Item = u64>) -> u64 {
    iter.fold(0u64, u64::saturating_add)
}

/// Sum of `iter` as `f64` (floating-point addition cannot panic or overflow
/// into an error): the form of `Iterator::sum` that is allowed.
pub(crate) fn sum_f64(iter: impl Iterator<Item = f64>) -> f64 {
    // `Iterator::sum` for floats starts from -0.0; so does this fold.
    iter.fold(-0.0, |acc, x| acc + x)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests compare the helpers with the standard library calls they replace"
)]
mod tests {
    use super::*;

    #[test]
    fn filled_and_capacity() {
        assert_eq!(filled(3, 7u8), Ok(vec![7, 7, 7]));
        assert_eq!(filled(0, 7u8), Ok(Vec::new()));
        assert_eq!(filled(usize::MAX, 0u64), Err(Error::AllocationFailed));
        let v: Vec<u32> = with_capacity(10);
        assert_eq!(v.len(), 0);
        assert!(v.capacity() >= 10);
        let huge: Vec<u64> = with_capacity(usize::MAX);
        assert_eq!((huge.len(), huge.capacity()), (0, 0));
    }

    #[test]
    fn copy_and_insert_check_their_arguments() {
        let mut d = [0u8; 3];
        assert_eq!(copy_exact(&mut d, &[1, 2, 3]), Some(()));
        assert_eq!(copy_exact(&mut d, &[9, 9]), None);
        assert_eq!(d, [1, 2, 3]);
        let mut v = vec![1, 2, 3];
        assert_eq!(insert(&mut v, 1, 9), Ok(()));
        assert_eq!(insert(&mut v, 4, 8), Ok(()));
        assert_eq!(
            insert(&mut v, 6, 7),
            Err(Error::InvariantViolated("insert index out of range"))
        );
        assert_eq!(v, [1, 9, 2, 3, 8]);
    }

    #[test]
    fn bytes_for_bits_is_div_ceil() {
        for bits in (0..=100u64).chain([u64::MAX - 8, u64::MAX - 7, u64::MAX - 1, u64::MAX]) {
            assert_eq!(bytes_for_bits(bits), bits.div_ceil(8), "{bits}");
        }
    }

    #[test]
    fn rotate_and_div_ceil() {
        let mut a = [1, 2, 3];
        rotate_right_one(&mut a);
        assert_eq!(a, [3, 1, 2]);
        rotate_right_one(&mut <[u8; 0]>::default());
        for a in 0..20usize {
            for b in 1..6usize {
                assert_eq!(div_ceil(a, b), a.div_ceil(b));
            }
            assert_eq!(div_ceil(a, 0), 0);
        }
        assert_eq!(div_ceil(usize::MAX, 2), usize::MAX.div_ceil(2));
    }

    #[test]
    fn chunks_tolerate_a_zero_size() {
        let mut d = [1u8, 2, 3, 4, 5];
        assert_eq!(chunks(&d, 2).count(), 3);
        assert_eq!(chunks(&d, 0).count(), 0);
        assert_eq!(chunks_exact(&d, 2).count(), 2);
        assert_eq!(chunks_exact(&d, 0).count(), 0);
        assert_eq!(chunks_mut(&mut d, 0).count(), 0);
        assert_eq!(chunks_exact_mut(&mut d, 2).count(), 2);
        assert_eq!(chunks_exact_mut(&mut d, 0).count(), 0);
    }

    #[test]
    fn step_by_tolerates_zero() {
        assert_eq!(step_by(0..6, 2).collect::<Vec<_>>(), [0, 2, 4]);
        assert_eq!(step_by(0..3, 0).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn sorts_and_sums() {
        let mut v = [3, 1, 2];
        sort_unstable_by_total(&mut v, Ord::cmp);
        assert_eq!(v, [1, 2, 3]);
        sort_by_total(&mut v, |a, b| b.cmp(a));
        assert_eq!(v, [3, 2, 1]);
        assert_eq!(sum_u64([1u64, 2].into_iter()), Some(3));
        assert_eq!(sum_u64([u64::MAX, 1].into_iter()), None);
        assert_eq!(sum_u64_saturating([u64::MAX, 1].into_iter()), u64::MAX);
        assert_eq!(sum_f64([0.5f64, 0.25].into_iter()), 0.75);
        let none = || core::iter::empty::<f64>();
        assert_eq!(sum_f64(none()).to_bits(), none().sum::<f64>().to_bits());
    }
}
