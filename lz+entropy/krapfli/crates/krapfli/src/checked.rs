// SPDX-License-Identifier: MIT
//! Checked replacements for standard library calls that can panic or abort,
//! which the workspace `clippy.toml` disallows (`disallowed-methods` and
//! `disallowed-macros`, see `docs/QUALITY_BASELINE.md`).
//!
//! Allocation helpers report failure as `None` instead of aborting. The few
//! disallowed calls that remain live in this module only, each behind a check
//! (or a type) that rules out its panic condition, with the reason in its
//! `#[allow]`.

use core::cmp::Reverse;

/// `len` copies of `value`: the fallible form of `vec![value; len]`.
///
/// Returns `None` if the allocation fails (including capacity overflow).
pub(crate) fn filled<T: Clone>(len: usize, value: T) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, value);
    Some(v)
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

/// Moves `items[index]` to the front and shifts `items[..index]` up by one
/// (one move-to-front step); does nothing if `index` is out of bounds.
pub(crate) fn move_to_front<T>(items: &mut [T], index: usize) {
    if let Some(prefix) = items.get_mut(..=index) {
        #[allow(
            clippy::disallowed_methods,
            reason = "`prefix` is non-empty, so rotating it by one cannot panic"
        )]
        prefix.rotate_right(1);
    }
}

/// Copies `src` into `dst`: the checked form of `slice::copy_from_slice`.
///
/// Returns `None`, copying nothing, if the lengths differ.
pub(crate) fn copy_exact<T: Copy>(dst: &mut [T], src: &[T]) -> Option<()> {
    if dst.len() != src.len() {
        return None;
    }
    // An element-wise loop here cost about 10% of decode speed on text
    // (dictionary words go through this copy); `copy_from_slice` is a memcpy.
    #[allow(
        clippy::disallowed_methods,
        reason = "the lengths were just checked to be equal, so the copy cannot panic"
    )]
    dst.copy_from_slice(src);
    Some(())
}

/// `ceil(bits / 8)`, the bytes needed for `bits` bits: the non-panicking
/// form of `bits.div_ceil(8)`, exact for every `u64`.
pub(crate) fn bytes_for_bits(bits: u64) -> u64 {
    bits.wrapping_shr(3)
        .saturating_add(u64::from(bits & 7 != 0))
}

/// Sort keys whose `Ord` is a total order by construction: primitive
/// unsigned integers and their [`Reverse`].
pub(crate) trait TotalKey: Ord {}

impl TotalKey for u8 {}
impl TotalKey for u32 {}
impl TotalKey for u64 {}
impl TotalKey for usize {}
impl<K: TotalKey> TotalKey for Reverse<K> {}

/// Stable sort by key: `slice::sort_by_key` restricted to [`TotalKey`] keys.
pub(crate) fn sort_by_key<T, K: TotalKey>(items: &mut [T], key: impl FnMut(&T) -> K) {
    #[allow(
        clippy::disallowed_methods,
        reason = "the sort panics only if the key order is not total; `TotalKey` admits only \
                  primitive unsigned integers and `Reverse` of them"
    )]
    items.sort_by_key(key);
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
        assert_eq!(filled(3, 7u8), Some(vec![7, 7, 7]));
        assert_eq!(filled(0, 7u8), Some(Vec::new()));
        assert_eq!(filled(usize::MAX, 0u64), None);
        let v: Vec<u32> = with_capacity(10);
        assert_eq!(v.len(), 0);
        assert!(v.capacity() >= 10);
        let huge: Vec<u64> = with_capacity(usize::MAX);
        assert_eq!((huge.len(), huge.capacity()), (0, 0));
    }

    #[test]
    fn move_to_front_matches_rotate() {
        let mut a = [0u8, 1, 2, 3, 4];
        move_to_front(&mut a, 3);
        assert_eq!(a, [3, 0, 1, 2, 4]);
        move_to_front(&mut a, 0);
        assert_eq!(a, [3, 0, 1, 2, 4]);
        move_to_front(&mut a, 5);
        assert_eq!(a, [3, 0, 1, 2, 4]);
        move_to_front(&mut a, 4);
        assert_eq!(a, [4, 3, 0, 1, 2]);
    }

    #[test]
    fn copy_exact_checks_lengths() {
        let mut d = [0u8; 3];
        assert_eq!(copy_exact(&mut d, &[1, 2, 3]), Some(()));
        assert_eq!(d, [1, 2, 3]);
        assert_eq!(copy_exact(&mut d, &[9, 9]), None);
        assert_eq!(d, [1, 2, 3]);
    }

    #[test]
    fn bytes_for_bits_is_div_ceil() {
        for bits in (0..=100u64).chain([u64::MAX - 8, u64::MAX - 7, u64::MAX - 1, u64::MAX]) {
            assert_eq!(bytes_for_bits(bits), bits.div_ceil(8), "{bits}");
        }
    }

    #[test]
    fn sort_is_stable() {
        let mut v = [(3u32, 'a'), (1, 'b'), (3, 'c'), (1, 'd')];
        sort_by_key(&mut v, |p| p.0);
        assert_eq!(v, [(1, 'b'), (1, 'd'), (3, 'a'), (3, 'c')]);
        sort_by_key(&mut v, |p| Reverse(p.0));
        assert_eq!(v, [(3, 'a'), (3, 'c'), (1, 'b'), (1, 'd')]);
    }
}
