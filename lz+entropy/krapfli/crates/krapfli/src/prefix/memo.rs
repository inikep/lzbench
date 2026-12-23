// SPDX-License-Identifier: MIT
//! Per-thread memos of pure prefix code computations, keyed by their full
//! inputs, so a hit returns exactly what the computation would.
//!
//! The header-aware code search measures many candidate codes exactly, and
//! the same code lengths (and, inside one measurement, the same code length
//! histograms) come up again and again: on small inputs about two thirds of
//! the exact encodings and nine tenths of the code length code choices
//! repeat an earlier one, as do two thirds of the fast encodings.

use crate::prefix::cl_code::ClCode;
use crate::prefix::write::{ComplexEncoding, PrefixCodeEncoding};
use crate::tables::NUM_CODE_LENGTH_SYMBOLS;
use core::borrow::Borrow;
use core::hash::{BuildHasherDefault, Hasher};
use std::cell::RefCell;
use std::collections::HashMap;
use std::thread::LocalKey;

/// Entries kept per memo and thread before it is cleared.
const CAPACITY: usize = 1 << 10;

/// A fast non-cryptographic hasher (multiply and rotate per 8-byte word).
#[derive(Debug, Default, Clone, Copy)]
struct WordHasher(u64);

impl WordHasher {
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

impl Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        for &b in rest {
            self.mix(u64::from(b));
        }
    }

    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    fn write_usize(&mut self, i: usize) {
        self.mix(u64::try_from(i).unwrap_or(u64::MAX));
    }
}

type Hash = BuildHasherDefault<WordHasher>;
type ClHist = [u32; NUM_CODE_LENGTH_SYMBOLS];
type Memo<K, V> = RefCell<HashMap<K, V, Hash>>;

thread_local! {
    static COMPLEX: Memo<Box<[u8]>, ComplexEncoding> = RefCell::new(HashMap::default());
    static ENCODINGS: Memo<(u32, Box<[u8]>), PrefixCodeEncoding> =
        RefCell::new(HashMap::default());
    static CL_CODES: Memo<ClHist, Option<ClCode>> = RefCell::new(HashMap::default());
}

/// The value of `key` in `memo`, computed by `compute` on a miss.
fn memoized<K, Q, V>(
    memo: &'static LocalKey<Memo<K, V>>,
    key: &Q,
    owned: impl FnOnce(&Q) -> K,
    compute: impl FnOnce(&Q) -> V,
) -> V
where
    K: Borrow<Q> + Eq + core::hash::Hash,
    Q: Eq + core::hash::Hash + ?Sized,
    V: Clone,
{
    // A memo that is busy (never the case in practice) just misses.
    let hit = memo.with(|m| m.try_borrow().ok().and_then(|m| m.get(key).cloned()));
    if let Some(found) = hit {
        return found;
    }
    let found = compute(key);
    memo.with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            if m.len() >= CAPACITY {
                m.clear();
            }
            m.insert(owned(key), found.clone());
        }
    });
    found
}

/// `compute(lengths)`, memoized per thread by the content of `lengths`.
pub(crate) fn complex(
    lengths: &[u8],
    compute: impl FnOnce(&[u8]) -> ComplexEncoding,
) -> ComplexEncoding {
    memoized(&COMPLEX, lengths, |l: &[u8]| Box::from(l), compute)
}

/// `compute(hist)`, memoized per thread by the content of `hist`.
pub(crate) fn cl_code(
    hist: &ClHist,
    compute: impl FnOnce(&ClHist) -> Option<ClCode>,
) -> Option<ClCode> {
    memoized(&CL_CODES, hist, |h| *h, compute)
}

/// `compute(lengths)` for an alphabet of `alphabet` symbols, memoized per
/// thread by both.
pub(crate) fn encoding(
    lengths: &[u8],
    alphabet: u32,
    compute: impl FnOnce(&[u8]) -> PrefixCodeEncoding,
) -> PrefixCodeEncoding {
    let key: (u32, Box<[u8]>) = (alphabet, lengths.into());
    memoized(&ENCODINGS, &key, Clone::clone, |k| compute(&k.1))
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use super::*;

    fn hash_words(words: &[u32]) -> u64 {
        let mut h = WordHasher::default();
        for &w in words {
            h.write_u32(w);
        }
        h.finish()
    }

    #[test]
    fn different_words_hash_apart() {
        assert_ne!(hash_words(&[1]), hash_words(&[2]));
        assert_ne!(hash_words(&[1, 2]), hash_words(&[2, 1]));
        assert_ne!(hash_words(&[7]), 0);
    }

    #[test]
    fn bytes_and_sizes_reach_the_state() {
        let state = |feed: fn(&mut WordHasher)| {
            let mut h = WordHasher::default();
            feed(&mut h);
            h.finish()
        };
        // Nine bytes: one full word and one trailing byte, each of which matters.
        let nine = state(|h| h.write(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
        assert_ne!(nine, 0);
        assert_ne!(nine, state(|h| h.write(&[1, 2, 3, 4, 5, 6, 7, 8, 10])));
        assert_ne!(nine, state(|h| h.write(&[2, 2, 3, 4, 5, 6, 7, 8, 9])));
        assert_ne!(state(|h| h.write_usize(3)), 0);
        assert_eq!(state(|h| h.write_usize(3)), state(|h| h.write_u32(3)));
    }

    #[test]
    fn mixing_a_word_is_a_bijection_of_the_word() {
        // From any state, the word is xored in and the result multiplied by an
        // odd constant, so two different words never lead to the same state.
        // Take a word that only sets a bit the rotated state already has.
        let mut state = WordHasher::default();
        state.write_u32(1);
        let rotated = state.0.rotate_left(5);
        let bit = rotated & rotated.wrapping_neg();
        assert_ne!(bit, 0);
        let (mut a, mut b) = (state, state);
        a.mix(0);
        b.mix(bit);
        assert_ne!(a.finish(), b.finish());
    }

    #[test]
    fn a_memo_holds_many_entries() {
        // A fresh thread starts with empty memos.
        std::thread::spawn(|| {
            let first = [1u32; NUM_CODE_LENGTH_SYMBOLS];
            let second = [2u32; NUM_CODE_LENGTH_SYMBOLS];
            assert!(cl_code(&first, |_| None).is_none());
            assert!(cl_code(&second, |_| None).is_none());
            // A hit never calls the closure.
            assert!(cl_code(&first, |_| panic!("the first entry was dropped")).is_none());
            assert_eq!(CL_CODES.with(|m| m.borrow().len()), 2);
        })
        .join()
        .unwrap();
    }
}
