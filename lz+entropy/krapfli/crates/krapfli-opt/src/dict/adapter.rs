// SPDX-License-Identifier: MIT
//! Connects [`DictIndex`] to the parser's [`DictMatcher`] trait.
//!
//! [`crate::parse::DictMatch`] and [`super::DictMatch`] have the same three
//! fields with the same meaning (`len` = input bytes covered, `copy_len` =
//! encoded copy length, `word_offset` = distance minus `max_distance + 1`),
//! so the conversion is field by field.

use super::{DictIndex, sort_dedup_tail};
use crate::parse::{DictMatch, DictMatcher};

impl DictMatcher for DictIndex {
    /// Appends the same matches as [`DictIndex::matches_at`]: the smallest
    /// `word_offset` for each (`len`, `copy_len`).
    fn matches_at(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>) {
        let start = out.len();
        self.collect(data, pos, &mut |m| {
            out.push(DictMatch {
                len: m.len,
                copy_len: m.copy_len,
                word_offset: m.word_offset,
            });
        });
        sort_dedup_tail(out, start, |m| (m.len, m.copy_len, m.word_offset), true);
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
mod tests {
    use super::*;

    #[test]
    fn trait_matches_inherent() {
        let index = DictIndex::shared().unwrap();
        let data = b"Hello, the world of the time and \xc2\xa0People";
        for pos in 0..data.len() {
            let mut a = Vec::new();
            index.matches_at(data, pos, &mut a);
            let mut b = vec![DictMatch {
                len: 0,
                copy_len: 0,
                word_offset: 0,
            }];
            DictMatcher::matches_at(index, data, pos, &mut b);
            assert_eq!(b.len(), a.len() + 1);
            for (x, y) in a.iter().zip(b.iter().skip(1)) {
                assert_eq!(
                    (x.len, x.copy_len, x.word_offset),
                    (y.len, y.copy_len, y.word_offset)
                );
            }
        }
    }
}
