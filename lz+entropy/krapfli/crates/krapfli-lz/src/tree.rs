// SPDX-License-Identifier: MIT
//! Storage for the binary search tree: a cyclic array of child links plus bucket roots.
//!
//! Every position `p` that has at least two bytes left owns the node slot pair
//! `2 * (p % cyc)` (left child) and `2 * (p % cyc) + 1` (right child). Links hold
//! positions (not slots), with [`EMPTY`] for "no child". A slot pair is reused by
//! position `p + cyc`, which is safe because `cyc > max_distance`, so by then `p` is
//! outside the window and every walk stops before reading a stale pair.

use crate::Error;

/// Link value meaning "no node".
pub(crate) const EMPTY: u32 = u32::MAX;

/// Number of tree roots: one per two-byte prefix.
const ROOTS: usize = 1 << 16;

/// Allocates `len` copies of `value` with a fallible reservation.
///
/// # Errors
///
/// [`Error::AllocationFailed`] if the reservation fails.
pub(crate) fn filled_vec(len: usize, value: u32) -> Result<Vec<u32>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed)?;
    v.resize(len, value);
    Ok(v)
}

/// The root bucket of position `pos`: its first two bytes as a little-endian `u16`.
///
/// Returns `None` when fewer than two bytes remain. Invariant: result `< ROOTS`.
pub(crate) fn bucket_key(data: &[u8], pos: usize) -> Option<usize> {
    let pair = data.get(pos..)?.first_chunk::<2>()?;
    Some(usize::from(u16::from_le_bytes(*pair)))
}

/// Child-link arrays and bucket roots.
pub(crate) struct Tree {
    /// `son[2 * s]` is the left (smaller) child, `son[2 * s + 1]` the right (larger)
    /// child of the node in slot `s`.
    son: Vec<u32>,
    /// `roots[k]` is the most recently inserted position whose first two bytes are `k`.
    roots: Vec<u32>,
    /// Number of slots. Invariant: `cyc >= 1` and (`cyc > max_distance` or `cyc >= n`).
    cyc: usize,
}

impl Tree {
    /// Creates an empty tree for `n` input bytes and the given window.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationFailed`] or [`Error::InputTooLarge`] on size overflow.
    pub(crate) fn new(n: usize, max_distance: usize) -> Result<Self, Error> {
        let cyc = n.min(max_distance.saturating_add(1)).max(1);
        let son_len = cyc.checked_mul(2).ok_or(Error::InputTooLarge)?;
        Ok(Self {
            son: filled_vec(son_len, EMPTY)?,
            roots: filled_vec(ROOTS, EMPTY)?,
            cyc,
        })
    }

    /// Index of the left-child link of position `pos`; the right child is the next index.
    ///
    /// # Errors
    ///
    /// [`Error::InvariantViolated`] cannot happen for `cyc >= 1` and `2 * cyc` that fit
    /// `usize` (both established by [`Tree::new`]); it is reported rather than panicking.
    pub(crate) fn slot(&self, pos: usize) -> Result<usize, Error> {
        pos.checked_rem(self.cyc)
            .and_then(|r| r.checked_mul(2))
            .ok_or(Error::InvariantViolated)
    }

    /// [`Tree::slot`] of `pos = i - dist`, given `slot_i = slot(i)`, without a
    /// division on the search path: `dist < cyc` holds for every distance
    /// inside the window (`cyc > max_distance` or `cyc >= n > i >= dist`), so
    /// the slot is `slot_i - 2 * dist`, wrapped once. Other distances fall
    /// back to [`Tree::slot`].
    ///
    /// # Errors
    ///
    /// As [`Tree::slot`].
    pub(crate) fn slot_back(&self, slot_i: usize, dist: usize, pos: usize) -> Result<usize, Error> {
        if dist >= self.cyc {
            return self.slot(pos);
        }
        let back = dist.checked_mul(2).ok_or(Error::InvariantViolated)?;
        match slot_i.checked_sub(back) {
            Some(s) => Ok(s),
            None => self
                .cyc
                .checked_mul(2)
                .and_then(|span| span.checked_sub(back))
                .and_then(|up| up.checked_add(slot_i))
                .ok_or(Error::InvariantViolated),
        }
    }

    /// Reads link `idx`.
    ///
    /// # Errors
    ///
    /// [`Error::InvariantViolated`] if `idx` is out of range.
    pub(crate) fn link(&self, idx: usize) -> Result<u32, Error> {
        self.son.get(idx).copied().ok_or(Error::InvariantViolated)
    }

    /// Writes link `idx`.
    ///
    /// # Errors
    ///
    /// [`Error::InvariantViolated`] if `idx` is out of range.
    pub(crate) fn set_link(&mut self, idx: usize, value: u32) -> Result<(), Error> {
        let cell = self.son.get_mut(idx).ok_or(Error::InvariantViolated)?;
        *cell = value;
        Ok(())
    }

    /// Makes `pos` the root of bucket `key` and returns the previous root.
    ///
    /// # Errors
    ///
    /// [`Error::InvariantViolated`] if `key >= ROOTS`.
    pub(crate) fn replace_root(&mut self, key: usize, pos: u32) -> Result<u32, Error> {
        let cell = self.roots.get_mut(key).ok_or(Error::InvariantViolated)?;
        Ok(core::mem::replace(cell, pos))
    }

    /// Bytes of heap memory held.
    pub(crate) fn heap_bytes(&self) -> usize {
        let words = self.son.capacity().saturating_add(self.roots.capacity());
        words.saturating_mul(core::mem::size_of::<u32>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_and_links() {
        let mut t = Tree::new(10, 3).unwrap();
        assert_eq!(t.slot(0).unwrap(), 0);
        assert_eq!(t.slot(5).unwrap(), 2);
        assert_eq!(t.link(7).unwrap(), EMPTY);
        t.set_link(7, 4).unwrap();
        assert_eq!(t.link(7).unwrap(), 4);
        assert!(t.link(8).is_err());
        assert!(t.set_link(8, 1).is_err());
        assert_eq!(t.replace_root(3, 9).unwrap(), EMPTY);
        assert_eq!(t.replace_root(3, 10).unwrap(), 9);
        assert!(t.replace_root(ROOTS, 1).is_err());
        assert!(t.heap_bytes() >= 4 * ROOTS);
    }

    #[test]
    fn slot_back_matches_slot() {
        let cases = [(10, 3), (10, 100), (1, 1), (7, 6), (7, 7)];
        for (n, max_distance) in cases {
            let t = Tree::new(n, max_distance).unwrap();
            let pairs = (0..n + 20).flat_map(|i| (0..=i).map(move |d| (i, d)));
            for (i, dist) in pairs {
                let pos = i - dist;
                let back = t.slot_back(t.slot(i).unwrap(), dist, pos).unwrap();
                assert_eq!(back, t.slot(pos).unwrap(), "{n} {max_distance} {i} {dist}");
            }
        }
    }

    #[test]
    fn empty_input_has_one_slot() {
        let t = Tree::new(0, 100).unwrap();
        assert_eq!(t.slot(123).unwrap(), 0);
    }

    #[test]
    fn bucket_keys() {
        assert_eq!(bucket_key(b"ab", 0), Some(0x6261));
        assert_eq!(bucket_key(b"ab", 1), None);
        assert_eq!(bucket_key(b"ab", 5), None);
    }
}
