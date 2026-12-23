// SPDX-License-Identifier: MIT
//! Checked forms of the standard library calls that the workspace
//! `clippy.toml` disallows (see `docs/QUALITY_BASELINE.md`).
//!
//! Each disallowed call that the encoder still needs lives here, behind a
//! check that rules out its panic condition, with the reason in its
//! `#[allow]`. The adopted code calls these helpers instead. Where a check
//! fails, which the encoder's invariants rule out, the helper does the
//! nearest harmless thing (copies the common prefix, splits nothing) instead
//! of panicking; the differential tests against the C encoder would show any
//! change in output.

use alloc::vec::Vec;
use core::ops::Range;

/// Copies `source` into `target`; when the lengths differ, only the common
/// prefix.
#[inline]
pub(crate) fn copy<T: Copy>(target: &mut [T], source: &[T]) {
    let len = target.len().min(source.len());
    if let (Some(target), Some(source)) = (target.get_mut(..len), source.get(..len)) {
        #[allow(
            clippy::disallowed_methods,
            reason = "both slices were cut to the same length, so the copy cannot panic"
        )]
        target.copy_from_slice(source);
    }
}

/// Clones `source` into `target`; when the lengths differ, only the common
/// prefix.
#[inline]
pub(crate) fn clone_into<T: Clone>(target: &mut [T], source: &[T]) {
    let len = target.len().min(source.len());
    if let (Some(target), Some(source)) = (target.get_mut(..len), source.get(..len)) {
        #[allow(
            clippy::disallowed_methods,
            reason = "both slices were cut to the same length, so the clone cannot panic"
        )]
        target.clone_from_slice(source);
    }
}

/// Copies `slice[source]` to `slice[dest..]`; does nothing when either range
/// is out of bounds.
#[inline]
pub(crate) fn copy_within<T: Copy>(slice: &mut [T], source: Range<usize>, dest: usize) {
    let in_bounds = source.start <= source.end
        && source.end <= slice.len()
        && dest
            .checked_add(source.end.saturating_sub(source.start))
            .is_some_and(|end| end <= slice.len());
    if in_bounds {
        #[allow(
            clippy::disallowed_methods,
            reason = "both ranges were checked against the length above"
        )]
        slice.copy_within(source, dest);
    }
}

/// Grows `vec` by at least `additional` elements of capacity.
#[inline]
pub(crate) fn reserve<T>(vec: &mut Vec<T>, additional: usize) {
    #[allow(
        clippy::disallowed_methods,
        reason = "an allocation failure aborts, as every Vec growth in this crate does \
                  (docs/development/SEED_ENCODER_AUDIT.md, input-driven allocation sizes)"
    )]
    vec.reserve(additional);
}

/// Grows `vec` to exactly `additional` more elements of capacity, as the C
/// encoder's allocations do.
#[inline]
pub(crate) fn reserve_exact<T>(vec: &mut Vec<T>, additional: usize) {
    #[allow(
        clippy::disallowed_methods,
        reason = "an allocation failure aborts, as every Vec growth in this crate does \
                  (docs/development/SEED_ENCODER_AUDIT.md, input-driven allocation sizes)"
    )]
    vec.reserve_exact(additional);
}

/// A vector of `len` copies of `value`. For a zero value the allocator serves
/// zeroed memory, whose pages are not touched until they are written.
#[inline]
pub(crate) fn filled<T: Clone>(value: T, len: usize) -> Vec<T> {
    #[allow(
        clippy::disallowed_macros,
        reason = "the zero-fill path of `vec!` is the only safe zeroed allocation; an \
                  allocation failure aborts, as every Vec growth in this crate does"
    )]
    let vec = vec![value; len];
    vec
}

/// `numerator / divisor` rounded up; zero when `divisor` is zero.
#[inline]
pub(crate) const fn div_ceil(numerator: usize, divisor: usize) -> usize {
    match (
        numerator.checked_div(divisor),
        numerator.checked_rem(divisor),
    ) {
        (Some(quotient), Some(remainder)) if remainder != 0 => quotient.saturating_add(1),
        (Some(quotient), _) => quotient,
        _ => 0,
    }
}

/// Splits `slice` into chunks of `size` elements (at least one), the last one
/// possibly shorter.
#[inline]
pub(crate) fn chunks<T>(slice: &[T], size: usize) -> core::slice::Chunks<'_, T> {
    #[allow(
        clippy::disallowed_methods,
        reason = "the chunk size is raised to at least one, so `chunks` cannot panic"
    )]
    slice.chunks(size.max(1))
}

/// Splits `slice` into chunks of exactly `size` elements (at least one),
/// dropping a shorter remainder.
#[inline]
pub(crate) fn chunks_exact_mut<T>(
    slice: &mut [T],
    size: usize,
) -> core::slice::ChunksExactMut<'_, T> {
    #[allow(
        clippy::disallowed_methods,
        reason = "the chunk size is raised to at least one, so `chunks_exact_mut` cannot panic"
    )]
    slice.chunks_exact_mut(size.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_cover_the_common_prefix() {
        let mut target = [0u8; 4];
        copy(&mut target, &[1, 2]);
        assert_eq!(target, [1, 2, 0, 0]);
        copy(&mut target, &[5, 6, 7, 8, 9]);
        assert_eq!(target, [5, 6, 7, 8]);
        let mut strings = [String::new(), String::new()];
        clone_into(&mut strings, &[String::from("a")]);
        assert_eq!(strings, [String::from("a"), String::new()]);
    }

    #[test]
    fn copy_within_checks_both_ranges() {
        let mut data = [1, 2, 3, 4, 5];
        copy_within(&mut data, 0..2, 3);
        assert_eq!(data, [1, 2, 3, 1, 2]);
        copy_within(&mut data, 0..2, 4);
        copy_within(&mut data, 4..6, 0);
        #[allow(
            clippy::reversed_empty_ranges,
            reason = "an inverted range is the case under test"
        )]
        copy_within(&mut data, 3..1, 0);
        assert_eq!(data, [1, 2, 3, 1, 2]);
    }

    #[test]
    fn growth_and_fill_helpers() {
        let mut vec: Vec<u32> = Vec::new();
        reserve(&mut vec, 3);
        assert!(vec.capacity() >= 3);
        reserve_exact(&mut vec, 10);
        assert!(vec.capacity() >= 10);
        assert_eq!(filled(7u8, 3), [7, 7, 7]);
    }

    #[test]
    fn division_rounds_up_and_tolerates_zero() {
        assert_eq!(div_ceil(0, 8), 0);
        assert_eq!(div_ceil(1, 8), 1);
        assert_eq!(div_ceil(16, 8), 2);
        assert_eq!(div_ceil(17, 8), 3);
        assert_eq!(div_ceil(5, 0), 0);
    }

    #[test]
    fn chunk_sizes_are_at_least_one() {
        assert_eq!(chunks(&[1, 2, 3], 2).count(), 2);
        assert_eq!(chunks(&[1, 2, 3], 0).count(), 3);
        let mut data = [0u8; 5];
        assert_eq!(chunks_exact_mut(&mut data, 2).count(), 2);
        assert_eq!(chunks_exact_mut(&mut data, 0).count(), 5);
    }
}
