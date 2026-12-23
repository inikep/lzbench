// SPDX-License-Identifier: MIT
//! The 121 static dictionary word transforms (RFC 7932 section 8, Appendix B).
//!
//! The table is ported from `c/common/transform.c` of Google Brotli v1.2.1
//! (MIT license), and [`apply`] reproduces the reference decoder's behavior
//! byte for byte, including its simplified UTF-8 uppercasing.

use crate::checked;

/// Number of transforms.
pub const NUM_TRANSFORMS: u32 = 121;

/// Longest possible transformed word (prefix + 24-byte word + suffix).
pub const MAX_TRANSFORMED_LEN: usize = 64;

/// The elementary operation of a transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Copy the word unchanged.
    Identity,
    /// Drop the last `n` bytes (1..=9).
    OmitLast(u8),
    /// Drop the first `n` bytes (1..=9).
    OmitFirst(u8),
    /// Uppercase the first character.
    UppercaseFirst,
    /// Uppercase every character.
    UppercaseAll,
}

/// A transformed dictionary word held inline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transformed {
    buf: [u8; MAX_TRANSFORMED_LEN],
    len: usize,
}

impl Transformed {
    /// The transformed bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.buf.get(..self.len).unwrap_or(&[])
    }

    fn push(&mut self, b: u8) {
        if let Some(slot) = self.buf.get_mut(self.len) {
            *slot = b;
            self.len = self.len.saturating_add(1);
        }
    }
}

/// Looks up transform `id`.
fn entry(id: u32) -> Option<(&'static [u8], Kind, &'static [u8])> {
    TRANSFORMS.get(usize::try_from(id).ok()?).copied()
}

/// Bytes of `word` left after an omit transform (none for other kinds).
fn trimmed(word: &[u8], kind: Kind) -> &[u8] {
    match kind {
        Kind::OmitLast(n) => {
            let keep = word.len().saturating_sub(usize::from(n));
            word.get(..keep).unwrap_or(&[])
        }
        Kind::OmitFirst(n) => word.get(usize::from(n)..).unwrap_or(&[]),
        _ => word,
    }
}

/// Length of transform `id` applied to a word of `word_len` bytes.
#[must_use]
pub fn transformed_len(word_len: usize, id: u32) -> Option<usize> {
    let (prefix, kind, suffix) = entry(id)?;
    let omitted = match kind {
        Kind::OmitLast(n) | Kind::OmitFirst(n) => usize::from(n),
        _ => 0,
    };
    let body = word_len.saturating_sub(omitted);
    prefix.len().checked_add(body)?.checked_add(suffix.len())
}

/// Reference uppercasing of one character at `at`; returns the step in bytes.
fn uppercase_at(buf: &mut [u8], at: usize) -> usize {
    let first = buf.get(at).copied().unwrap_or(0);
    if first < 0xC0 {
        if first.is_ascii_lowercase()
            && let Some(b) = buf.get_mut(at)
        {
            *b ^= 32;
        }
        return 1;
    }
    if first < 0xE0 {
        if let Some(b) = buf.get_mut(at.saturating_add(1)) {
            *b ^= 32;
        }
        return 2;
    }
    if let Some(b) = buf.get_mut(at.saturating_add(2)) {
        *b ^= 5;
    }
    3
}

/// Applies transform `id` to `word`; `None` if `id >= 121` or the word is too long.
#[must_use]
pub fn apply(word: &[u8], id: u32) -> Option<Transformed> {
    let (prefix, kind, suffix) = entry(id)?;
    if word.len() > 24 {
        return None;
    }
    let body = trimmed(word, kind);
    // Two bytes of slack: the reference may modify bytes past the word end,
    // which are then overwritten by the suffix or lie beyond the output.
    let mut tmp = [0u8; 26];
    let len = body.len();
    checked::copy_exact(tmp.get_mut(..len)?, body)?;
    match kind {
        Kind::UppercaseFirst => {
            uppercase_at(&mut tmp, 0);
        }
        Kind::UppercaseAll => {
            let mut at = 0usize;
            while at < len {
                at = at.saturating_add(uppercase_at(&mut tmp, at));
            }
        }
        _ => {}
    }
    let mut out = Transformed {
        buf: [0; MAX_TRANSFORMED_LEN],
        len: 0,
    };
    for &b in prefix.iter().chain(tmp.get(..len)?).chain(suffix) {
        out.push(b);
    }
    Some(out)
}

#[rustfmt::skip]
/// The 121 RFC 7932 transforms as (prefix, kind, suffix).
pub(crate) const TRANSFORMS: [(&[u8], Kind, &[u8]); 121] = [
    (b"", Kind::Identity, b""),
    (b"", Kind::Identity, b" "),
    (b" ", Kind::Identity, b" "),
    (b"", Kind::OmitFirst(1), b""),
    (b"", Kind::UppercaseFirst, b" "),
    (b"", Kind::Identity, b" the "),
    (b" ", Kind::Identity, b""),
    (b"s ", Kind::Identity, b" "),
    (b"", Kind::Identity, b" of "),
    (b"", Kind::UppercaseFirst, b""),
    (b"", Kind::Identity, b" and "),
    (b"", Kind::OmitFirst(2), b""),
    (b"", Kind::OmitLast(1), b""),
    (b", ", Kind::Identity, b" "),
    (b"", Kind::Identity, b", "),
    (b" ", Kind::UppercaseFirst, b" "),
    (b"", Kind::Identity, b" in "),
    (b"", Kind::Identity, b" to "),
    (b"e ", Kind::Identity, b" "),
    (b"", Kind::Identity, b"\x22"),
    (b"", Kind::Identity, b"."),
    (b"", Kind::Identity, b"\x22>"),
    (b"", Kind::Identity, b"\x0a"),
    (b"", Kind::OmitLast(3), b""),
    (b"", Kind::Identity, b"]"),
    (b"", Kind::Identity, b" for "),
    (b"", Kind::OmitFirst(3), b""),
    (b"", Kind::OmitLast(2), b""),
    (b"", Kind::Identity, b" a "),
    (b"", Kind::Identity, b" that "),
    (b" ", Kind::UppercaseFirst, b""),
    (b"", Kind::Identity, b". "),
    (b".", Kind::Identity, b""),
    (b" ", Kind::Identity, b", "),
    (b"", Kind::OmitFirst(4), b""),
    (b"", Kind::Identity, b" with "),
    (b"", Kind::Identity, b"'"),
    (b"", Kind::Identity, b" from "),
    (b"", Kind::Identity, b" by "),
    (b"", Kind::OmitFirst(5), b""),
    (b"", Kind::OmitFirst(6), b""),
    (b" the ", Kind::Identity, b""),
    (b"", Kind::OmitLast(4), b""),
    (b"", Kind::Identity, b". The "),
    (b"", Kind::UppercaseAll, b""),
    (b"", Kind::Identity, b" on "),
    (b"", Kind::Identity, b" as "),
    (b"", Kind::Identity, b" is "),
    (b"", Kind::OmitLast(7), b""),
    (b"", Kind::OmitLast(1), b"ing "),
    (b"", Kind::Identity, b"\x0a\x09"),
    (b"", Kind::Identity, b":"),
    (b" ", Kind::Identity, b". "),
    (b"", Kind::Identity, b"ed "),
    (b"", Kind::OmitFirst(9), b""),
    (b"", Kind::OmitFirst(7), b""),
    (b"", Kind::OmitLast(6), b""),
    (b"", Kind::Identity, b"("),
    (b"", Kind::UppercaseFirst, b", "),
    (b"", Kind::OmitLast(8), b""),
    (b"", Kind::Identity, b" at "),
    (b"", Kind::Identity, b"ly "),
    (b" the ", Kind::Identity, b" of "),
    (b"", Kind::OmitLast(5), b""),
    (b"", Kind::OmitLast(9), b""),
    (b" ", Kind::UppercaseFirst, b", "),
    (b"", Kind::UppercaseFirst, b"\x22"),
    (b".", Kind::Identity, b"("),
    (b"", Kind::UppercaseAll, b" "),
    (b"", Kind::UppercaseFirst, b"\x22>"),
    (b"", Kind::Identity, b"=\x22"),
    (b" ", Kind::Identity, b"."),
    (b".com/", Kind::Identity, b""),
    (b" the ", Kind::Identity, b" of the "),
    (b"", Kind::UppercaseFirst, b"'"),
    (b"", Kind::Identity, b". This "),
    (b"", Kind::Identity, b","),
    (b".", Kind::Identity, b" "),
    (b"", Kind::UppercaseFirst, b"("),
    (b"", Kind::UppercaseFirst, b"."),
    (b"", Kind::Identity, b" not "),
    (b" ", Kind::Identity, b"=\x22"),
    (b"", Kind::Identity, b"er "),
    (b" ", Kind::UppercaseAll, b" "),
    (b"", Kind::Identity, b"al "),
    (b" ", Kind::UppercaseAll, b""),
    (b"", Kind::Identity, b"='"),
    (b"", Kind::UppercaseAll, b"\x22"),
    (b"", Kind::UppercaseFirst, b". "),
    (b" ", Kind::Identity, b"("),
    (b"", Kind::Identity, b"ful "),
    (b" ", Kind::UppercaseFirst, b". "),
    (b"", Kind::Identity, b"ive "),
    (b"", Kind::Identity, b"less "),
    (b"", Kind::UppercaseAll, b"'"),
    (b"", Kind::Identity, b"est "),
    (b" ", Kind::UppercaseFirst, b"."),
    (b"", Kind::UppercaseAll, b"\x22>"),
    (b" ", Kind::Identity, b"='"),
    (b"", Kind::UppercaseFirst, b","),
    (b"", Kind::Identity, b"ize "),
    (b"", Kind::UppercaseAll, b"."),
    (b"\xc2\xa0", Kind::Identity, b""),
    (b" ", Kind::Identity, b","),
    (b"", Kind::UppercaseFirst, b"=\x22"),
    (b"", Kind::UppercaseAll, b"=\x22"),
    (b"", Kind::Identity, b"ous "),
    (b"", Kind::UppercaseAll, b", "),
    (b"", Kind::UppercaseFirst, b"='"),
    (b" ", Kind::UppercaseFirst, b","),
    (b" ", Kind::UppercaseAll, b"=\x22"),
    (b" ", Kind::UppercaseAll, b", "),
    (b"", Kind::UppercaseAll, b","),
    (b"", Kind::UppercaseAll, b"("),
    (b"", Kind::UppercaseAll, b". "),
    (b" ", Kind::UppercaseAll, b"."),
    (b"", Kind::UppercaseAll, b"='"),
    (b" ", Kind::UppercaseAll, b". "),
    (b" ", Kind::UppercaseFirst, b"=\x22"),
    (b" ", Kind::UppercaseAll, b"='"),
    (b" ", Kind::UppercaseFirst, b"='"),
];

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    #[test]
    fn table_shape() {
        assert_eq!(TRANSFORMS.len(), NUM_TRANSFORMS as usize);
        assert_eq!(TRANSFORMS[0], (&b""[..], Kind::Identity, &b""[..]));
        for (p, _, s) in TRANSFORMS {
            assert!(p.len() + 24 + s.len() <= MAX_TRANSFORMED_LEN);
        }
    }

    #[test]
    fn rfc_examples() {
        assert_eq!(apply(b"time", 0).unwrap().bytes(), b"time");
        assert_eq!(apply(b"time", 1).unwrap().bytes(), b"time ");
        assert_eq!(apply(b"time", 2).unwrap().bytes(), b" time ");
        assert_eq!(apply(b"time", 3).unwrap().bytes(), b"ime");
        assert_eq!(apply(b"time", 4).unwrap().bytes(), b"Time ");
        assert_eq!(apply(b"time", 9).unwrap().bytes(), b"Time");
        assert_eq!(apply(b"time", 44).unwrap().bytes(), b"TIME");
        assert_eq!(apply(b"time", 12).unwrap().bytes(), b"tim");
        assert_eq!(apply(b"time", 54).unwrap().bytes(), b"");
        assert_eq!(apply(b"time", 121), None);
        assert_eq!(apply(&[b'a'; 25], 0), None);
    }

    #[test]
    fn lengths_match_transformed_len() {
        for id in 0..NUM_TRANSFORMS {
            for w in [&b"time"[..], b"abcdefghijklmnopqrstuvwx"] {
                let t = apply(w, id).unwrap();
                assert_eq!(Some(t.bytes().len()), transformed_len(w.len(), id));
            }
        }
        assert_eq!(transformed_len(4, 121), None);
    }

    #[test]
    fn utf8_uppercase_model() {
        // Two-byte lead: flips bit 5 of the continuation byte.
        assert_eq!(
            apply(&[0xC3, 0xA9, b'a', b'b'], 9).unwrap().bytes(),
            &[0xC3, 0x89, b'a', b'b']
        );
        // Three-byte lead: xors the third byte with 5.
        assert_eq!(
            apply(&[0xE0, 1, 2, b'z'], 44).unwrap().bytes(),
            &[0xE0, 1, 7, b'Z']
        );
        // The xor must clear set bits: 5 ^ 5 is 0, not 5.
        assert_eq!(
            apply(&[0xE0, 1, 5, b'z'], 44).unwrap().bytes(),
            &[0xE0, 1, 0, b'Z']
        );
        // A lead byte at the end touches slack only.
        assert_eq!(
            apply(&[b'a', b'b', b'c', 0xE5], 44).unwrap().bytes(),
            &[b'A', b'B', b'C', 0xE5]
        );
    }

    #[test]
    fn two_byte_lead_starts_at_0xc0() {
        // 0xC0 is the lowest two-byte lead: it flips the continuation byte and not itself.
        assert_eq!(apply(&[0xC0, b'a'], 9).unwrap().bytes(), &[0xC0, b'A']);
        assert_eq!(
            apply(&[0xC0, b'a', b'b'], 44).unwrap().bytes(),
            &[0xC0, b'A', b'B']
        );
        // 0xBF is a lone continuation byte and is stepped over without a change.
        assert_eq!(apply(&[0xBF, b'a'], 9).unwrap().bytes(), &[0xBF, b'a']);
    }
}
