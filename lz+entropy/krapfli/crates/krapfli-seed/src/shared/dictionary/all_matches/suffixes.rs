// SPDX-License-Identifier: MIT
//! The suffix transforms of `BrotliFindAllStaticDictionaryMatchesFor`.
//!
//! The reference recognizes the bytes that follow a matched word through a
//! hand-written decision tree, one branch per RFC 7932 transform it tries.
//! Each table below lists the leaves of one such tree, in the reference's
//! order: the bytes that must follow the word and the transform id it then
//! records. A leaf whose bytes are a prefix of another (`" "` and `" the "`)
//! is listed separately, as the tree records both. The largest tree is split
//! on its first one or two bytes, as the reference's is, so that a lookup
//! tries only the leaves that can still match. Recording a match keeps the
//! minimum per length, so the order in which leaves are tried does not change
//! the result.

/// A dictionary word that matched, and the per-length table it reports into.
pub(super) struct Hit<'m> {
    /// Index of the word among those of its length.
    pub(super) id: usize,
    /// Length of the word.
    pub(super) len: usize,
    /// How many words of this length the dictionary holds.
    pub(super) count: usize,
    /// Best packed match per length.
    pub(super) matches: &'m mut [u32],
}

impl Hit<'_> {
    /// Records the word under `transform` as a match of `len` bytes.
    #[inline]
    pub(super) fn add_len(&mut self, transform: usize, len: usize) {
        let distance = self.id.saturating_add(transform.saturating_mul(self.count));
        super::add_match(distance, len, self.len, self.matches);
    }

    /// Records the word under `transform` as a match `extra` bytes longer
    /// than the word itself.
    #[inline]
    pub(super) fn add(&mut self, transform: usize, extra: usize) {
        self.add_len(transform, self.len.saturating_add(extra));
    }

    /// Records every leaf of `rules` whose bytes start `rest`, the input
    /// `lead` bytes past the end of the word.
    #[inline]
    pub(super) fn add_suffixes(&mut self, rest: &[u8], lead: usize, rules: &[(&[u8], usize)]) {
        for &(bytes, transform) in rules {
            if follows(rest, bytes) {
                self.add(transform, lead.saturating_add(bytes.len()));
            }
        }
    }

    /// As [`Hit::add_suffixes`] for a tree shared by two variants: `first`
    /// selects the first transform id of each leaf, otherwise the second.
    /// `None` marks a leaf the variant does not have.
    #[inline]
    pub(super) fn add_variant_suffixes(
        &mut self,
        rest: &[u8],
        lead: usize,
        rules: &[VariantSuffix],
        first: bool,
    ) {
        for &(bytes, first_id, second_id) in rules {
            let transform = if first { first_id } else { second_id };
            if let Some(transform) = transform
                && follows(rest, bytes)
            {
                self.add(transform, lead.saturating_add(bytes.len()));
            }
        }
    }
}

/// Whether `rest` starts with `bytes`, which is never empty.
///
/// Tests the first byte alone before the rest, so most leaves are ruled out
/// by one comparison, as in the reference's tree, and the short compare stays
/// inline instead of calling `memcmp`.
#[inline]
fn follows(rest: &[u8], bytes: &[u8]) -> bool {
    bytes.first() == rest.first()
        && bytes.len() <= rest.len()
        && bytes.iter().zip(rest).all(|(want, have)| want == have)
}

/// One leaf of a tree two variants share: the bytes, then the transform id
/// for each variant.
pub(super) type VariantSuffix = (&'static [u8], Option<usize>, Option<usize>);

/// The leaves of `"" + IDENTITY + <suffix>` that can start `rest`.
///
/// Branching on the first byte, and after a space on the second, is the top
/// of the reference's tree. A space leaf appears in every space group.
pub(super) const fn identity(rest: &[u8]) -> &'static [(&'static [u8], usize)] {
    match rest {
        [b' ', b'a', ..] => &[
            (b" ", 1),
            (b" a ", 28),
            (b" as ", 46),
            (b" at ", 60),
            (b" and ", 10),
        ],
        [b' ', b'b', ..] => &[(b" ", 1), (b" by ", 38)],
        [b' ', b'i', ..] => &[(b" ", 1), (b" in ", 16), (b" is ", 47)],
        [b' ', b'f', ..] => &[(b" ", 1), (b" for ", 25), (b" from ", 37)],
        [b' ', b'o', ..] => &[(b" ", 1), (b" of ", 8), (b" on ", 45)],
        [b' ', b'n', ..] => &[(b" ", 1), (b" not ", 80)],
        [b' ', b't', ..] => &[(b" ", 1), (b" the ", 5), (b" that ", 29), (b" to ", 17)],
        [b' ', b'w', ..] => &[(b" ", 1), (b" with ", 35)],
        [b' ', ..] => &[(b" ", 1)],
        [first, ..] => identity_after(*first),
        [] => &[],
    }
}

/// The leaves of `"" + IDENTITY + <suffix>` that start with `first`, which
/// is not a space.
const fn identity_after(first: u8) -> &'static [(&'static [u8], usize)] {
    match first {
        b'"' => &[(b"\"", 19), (b"\">", 21)],
        b'.' => &[(b".", 20), (b". ", 31), (b". The ", 43), (b". This ", 75)],
        b',' => &[(b",", 76), (b", ", 14)],
        b'\n' => &[(b"\n", 22), (b"\n\t", 50)],
        b']' => &[(b"]", 24)],
        b'\'' => &[(b"'", 36)],
        b':' => &[(b":", 51)],
        b'(' => &[(b"(", 57)],
        b'=' => &[(b"=\"", 70), (b"='", 86)],
        b'a' => &[(b"al ", 84)],
        b'e' => &[(b"ed ", 53), (b"er ", 82), (b"est ", 95)],
        b'f' => &[(b"ful ", 90)],
        b'i' => &[(b"ive ", 92), (b"ize ", 100)],
        b'l' => &[(b"less ", 93), (b"ly ", 61)],
        b'o' => &[(b"ous ", 106)],
        _ => &[],
    }
}

/// `"" + kUppercase{All,First} + <suffix>`: all-caps id first.
pub(super) const UPPERCASE: &[VariantSuffix] = &[
    (b" ", Some(68), Some(4)),
    (b"\"", Some(87), Some(66)),
    (b"\">", Some(97), Some(69)),
    (b".", Some(101), Some(79)),
    (b". ", Some(114), Some(88)),
    (b",", Some(112), Some(99)),
    (b", ", Some(107), Some(58)),
    (b"'", Some(94), Some(74)),
    (b"(", Some(113), Some(78)),
    (b"=\"", Some(105), Some(104)),
    (b"='", Some(116), Some(108)),
];

/// `" " + IDENTITY + <suffix>` and `"." + IDENTITY + <suffix>`: the
/// space-prefixed id first.
pub(super) const SPACE_OR_DOT_IDENTITY: &[VariantSuffix] = &[
    (b" ", Some(2), Some(77)),
    (b"(", Some(89), Some(67)),
    (b",", Some(103), None),
    (b", ", Some(33), None),
    (b".", Some(71), None),
    (b". ", Some(52), None),
    (b"=\"", Some(81), None),
    (b"='", Some(98), None),
];

/// `" " + kUppercase{All,First} + <suffix>`: all-caps id first.
pub(super) const SPACE_UPPERCASE: &[VariantSuffix] = &[
    (b" ", Some(83), Some(15)),
    (b",", None, Some(109)),
    (b", ", Some(111), Some(65)),
    (b".", Some(115), Some(96)),
    (b". ", Some(117), Some(91)),
    (b"=\"", Some(110), Some(118)),
    (b"='", Some(119), Some(120)),
];
