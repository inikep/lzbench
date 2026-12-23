// SPDX-License-Identifier: MIT
//! Decomposition of the 121 transforms into prefix, body operation, and suffix.
//!
//! Every RFC 7932 transform produces `prefix + op(word) + suffix`, where `op`
//! is the identity, an uppercase operation, or an omission of the first or
//! last `n` bytes. The decomposition is derived from the public
//! [`krapfli::transform::apply`] by probing it, so this module never
//! duplicates the transform table and cannot drift from the decoder.

use krapfli::dictionary::MAX_WORD_LEN;
use krapfli::transform::{self, NUM_TRANSFORMS};

use crate::Error;
use crate::checked;

/// Number of body operation codes.
pub(super) const NUM_OPS: usize = 21;
/// Body operation code: the word unchanged.
const OP_IDENTITY: u8 = 0;
/// Body operation code: uppercase the first character.
const OP_UPPER_FIRST: u8 = 1;
/// Body operation code: uppercase every character.
const OP_UPPER_ALL: u8 = 2;
/// Omit-first-`n` has code `OP_OMIT_FIRST_BASE + n` (3..=11).
const OP_OMIT_FIRST_BASE: u8 = 2;
/// Omit-last-`n` has code `OP_OMIT_LAST_BASE + n` (12..=20).
const OP_OMIT_LAST_BASE: u8 = 11;
/// Largest `n` of the omit operations.
const MAX_OMIT: usize = 9;
/// Capacity of an inline affix.
const AFFIX_CAP: usize = 8;
/// Probe bytes `0x80..0x98`: unchanged by uppercasing and absent from every affix.
const PROBE_BASE: u8 = 0x80;
/// Length of a probe word (the longest dictionary word).
const PROBE_LEN: usize = 24;

/// Number of bytes an operation removes from the word.
pub(super) fn omitted(op: u8) -> u32 {
    match op {
        3..=11 => u32::from(op.wrapping_sub(OP_OMIT_FIRST_BASE)),
        12..=20 => u32::from(op.wrapping_sub(OP_OMIT_LAST_BASE)),
        _ => 0,
    }
}

/// Short byte string held inline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Affix {
    bytes: [u8; AFFIX_CAP],
    len: u8,
}

impl Affix {
    fn new(s: &[u8]) -> Option<Self> {
        let mut bytes = [0u8; AFFIX_CAP];
        checked::copy_exact(bytes.get_mut(..s.len())?, s)?;
        Some(Self {
            bytes,
            len: u8::try_from(s.len()).ok()?,
        })
    }

    /// The bytes.
    pub(super) fn as_slice(&self) -> &[u8] {
        self.bytes.get(..usize::from(self.len)).unwrap_or(&[])
    }

    /// Length in bytes.
    pub(super) fn len(self) -> u32 {
        u32::from(self.len)
    }
}

/// One transform as `prefix + op(word) + suffix`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shape {
    pub(super) prefix: Affix,
    pub(super) op: u8,
    pub(super) suffix: Affix,
}

fn is_probe(b: u8) -> bool {
    (PROBE_BASE..PROBE_BASE.wrapping_add(24)).contains(&b)
}

fn probe_word() -> [u8; PROBE_LEN] {
    let mut word = [0u8; PROBE_LEN];
    for (slot, value) in word.iter_mut().zip(PROBE_BASE..) {
        *slot = value;
    }
    word
}

/// Classifies the body operation from the omitted counts and casing.
fn classify(omit_first: usize, omit_last: usize, up_first: bool, up_rest: bool) -> Option<u8> {
    let first = u8::try_from(omit_first).ok()?;
    let last = u8::try_from(omit_last).ok()?;
    match (first, last, up_first, up_rest) {
        (0, 0, false, false) => Some(OP_IDENTITY),
        (0, 0, true, false) => Some(OP_UPPER_FIRST),
        (0, 0, true, true) => Some(OP_UPPER_ALL),
        (1..=9, 0, false, false) => Some(OP_OMIT_FIRST_BASE.wrapping_add(first)),
        (0, 1..=9, false, false) => Some(OP_OMIT_LAST_BASE.wrapping_add(last)),
        _ => None,
    }
}

/// Derives the shape of transform `id` by applying it to probe words.
fn derive(id: u32) -> Option<Shape> {
    let probe = transform::apply(&probe_word(), id)?;
    let bytes = probe.bytes();
    let start = bytes.iter().position(|&b| is_probe(b))?;
    let body_len = bytes
        .get(start..)?
        .iter()
        .take_while(|&&b| is_probe(b))
        .count();
    let end = start.checked_add(body_len)?;
    let omit_first = usize::from(bytes.get(start)?.wrapping_sub(PROBE_BASE));
    let omit_last = PROBE_LEN.checked_sub(omit_first)?.checked_sub(body_len)?;
    if omit_first > MAX_OMIT || omit_last > MAX_OMIT {
        return None;
    }
    let suffix = bytes.get(end..)?;
    if suffix.iter().any(|&b| is_probe(b)) {
        return None;
    }
    let lower = transform::apply(b"abcdefghijklmnopqrstuvwx", id)?;
    let body = lower.bytes().get(start..end)?;
    let up_first = body.first().is_some_and(u8::is_ascii_uppercase);
    let up_rest = body.iter().skip(1).any(u8::is_ascii_uppercase);
    Some(Shape {
        prefix: Affix::new(bytes.get(..start)?)?,
        op: classify(omit_first, omit_last, up_first, up_rest)?,
        suffix: Affix::new(suffix)?,
    })
}

/// Bit of transform `id` in a transform mask.
/// The reference uppercasing of the character at `at` (RFC 7932 section
/// 8, as in `krapfli::transform`); returns its length in bytes.
fn uppercase_at(buf: &mut [u8], at: usize) -> usize {
    let first = buf.get(at).copied().unwrap_or(0);
    let (step, offset, flip) = if first < 0xC0 {
        (1, 0, if first.is_ascii_lowercase() { 32 } else { 0 })
    } else if first < 0xE0 {
        (2, 1, 32)
    } else {
        (3, 2, 5)
    };
    if let Some(b) = buf.get_mut(at.saturating_add(offset)) {
        *b ^= flip;
    }
    step
}

fn bit(id: u32) -> u128 {
    1u128.checked_shl(id).unwrap_or(0)
}

/// Transform tables arranged for matching.
#[derive(Debug)]
pub(super) struct Tables {
    /// Shape of each transform, indexed by transform id.
    shapes: Vec<Shape>,
    /// Distinct prefixes; index 0 is the empty prefix.
    prefixes: Vec<Affix>,
    /// `groups[prefix][op]`: mask of the transforms with that prefix and op.
    groups: Vec<[u128; NUM_OPS]>,
    /// Mask of the transforms with an empty suffix.
    empty_suffix: u128,
    /// Distinct non-empty suffixes sorted by bytes, each with its transform mask.
    suffixes: Vec<(Affix, u128)>,
    /// Range of `suffixes` starting with each byte value.
    suffix_ranges: [(u8, u8); 256],
    /// Some transform using each op, if any.
    sample: [Option<u32>; NUM_OPS],
    /// Longest `prefix + suffix` among the transforms using each op.
    max_affix: [u32; NUM_OPS],
}

impl Tables {
    /// Derives the tables from the core crate's transform implementation.
    pub(super) fn new() -> Result<Self, Error> {
        let bad = Error::InvariantViolated("unexpected transform shape");
        let mut shapes = Vec::new();
        try_reserve(&mut shapes, 128)?;
        for id in 0..NUM_TRANSFORMS {
            shapes.push(derive(id).ok_or_else(|| bad.clone())?);
        }
        let mut tables = Self {
            shapes,
            prefixes: Vec::new(),
            groups: Vec::new(),
            empty_suffix: 0,
            suffixes: Vec::new(),
            suffix_ranges: [(0, 0); 256],
            sample: [None; NUM_OPS],
            max_affix: [0; NUM_OPS],
        };
        tables.index_prefixes()?;
        tables.index_suffixes()?;
        tables.index_ops().ok_or(bad)?;
        Ok(tables)
    }

    fn index_prefixes(&mut self) -> Result<(), Error> {
        try_reserve(&mut self.prefixes, 16)?;
        try_reserve(&mut self.groups, 16)?;
        self.prefixes.push(Affix::default());
        self.groups.push([0; NUM_OPS]);
        for (id, shape) in (0u32..).zip(&self.shapes) {
            let p = if let Some(p) = self.prefixes.iter().position(|a| *a == shape.prefix) {
                p
            } else {
                try_reserve(&mut self.prefixes, 1)?;
                try_reserve(&mut self.groups, 1)?;
                self.prefixes.push(shape.prefix);
                self.groups.push([0; NUM_OPS]);
                self.prefixes.len().saturating_sub(1)
            };
            let slot = self
                .groups
                .get_mut(p)
                .and_then(|g| g.get_mut(usize::from(shape.op)))
                .ok_or(Error::InvariantViolated("transform op out of range"))?;
            *slot |= bit(id);
        }
        Ok(())
    }

    fn index_suffixes(&mut self) -> Result<(), Error> {
        try_reserve(&mut self.suffixes, self.shapes.len())?;
        for (id, shape) in (0u32..).zip(&self.shapes) {
            if shape.suffix.len() == 0 {
                self.empty_suffix |= bit(id);
            } else if let Some(entry) = self.suffixes.iter_mut().find(|e| e.0 == shape.suffix) {
                entry.1 |= bit(id);
            } else {
                self.suffixes.push((shape.suffix, bit(id)));
            }
        }
        checked::sort_unstable_by_total(&mut self.suffixes, |a, b| {
            a.0.as_slice().cmp(b.0.as_slice())
        });
        for (i, (affix, _)) in (0u8..).zip(&self.suffixes) {
            let first = affix.as_slice().first().copied().unwrap_or(0);
            let Some(range) = self.suffix_ranges.get_mut(usize::from(first)) else {
                continue;
            };
            if range.1 == 0 {
                range.0 = i;
            }
            range.1 = range.1.saturating_add(1);
        }
        Ok(())
    }

    fn index_ops(&mut self) -> Option<()> {
        for (id, shape) in (0u32..).zip(&self.shapes) {
            let op = usize::from(shape.op);
            let sample = self.sample.get_mut(op)?;
            if sample.is_none() {
                *sample = Some(id);
            }
            let affix = shape.prefix.len().checked_add(shape.suffix.len())?;
            let max = self.max_affix.get_mut(op)?;
            *max = (*max).max(affix);
        }
        Some(())
    }

    /// Distinct prefixes; the position is the prefix id used by [`Self::group`].
    pub(super) fn prefixes(&self) -> &[Affix] {
        &self.prefixes
    }

    /// Mask of the transforms with prefix id `prefix` and body operation `op`.
    pub(super) fn group(&self, prefix: usize, op: u8) -> u128 {
        self.groups
            .get(prefix)
            .and_then(|g| g.get(usize::from(op)))
            .copied()
            .unwrap_or(0)
    }

    /// Mask of the transforms whose suffix is a prefix of `tail`.
    pub(super) fn suffix_mask(&self, tail: &[u8]) -> u128 {
        let mut mask = self.empty_suffix;
        let Some(&first) = tail.first() else {
            return mask;
        };
        let (start, count) = self
            .suffix_ranges
            .get(usize::from(first))
            .copied()
            .unwrap_or((0, 0));
        let end = usize::from(start).saturating_add(usize::from(count));
        let candidates = self.suffixes.get(usize::from(start)..end).unwrap_or(&[]);
        for (affix, bits) in candidates {
            if tail.starts_with(affix.as_slice()) {
                mask |= bits;
            }
        }
        mask
    }

    /// Suffix length of transform `id`.
    pub(super) fn suffix_len(&self, id: u32) -> u32 {
        self.shape(id).map_or(0, |s| s.suffix.len())
    }

    /// Shape of transform `id`.
    pub(super) fn shape(&self, id: u32) -> Option<&Shape> {
        self.shapes.get(usize::try_from(id).ok()?)
    }

    /// Body of `word` under operation `op` as (buffer, length), or `None` if
    /// no transform uses `op`. Computed by the core transform function, so the
    /// reference decoder's UTF-8 uppercasing is reproduced exactly.
    pub(super) fn body(&self, word: &[u8], op: u8) -> Option<([u8; MAX_BODY_LEN], usize)> {
        let id = (*self.sample.get(usize::from(op))?)?;
        let shape = self.shape(id)?;
        let out = transform::apply(word, id)?;
        let bytes = out.bytes();
        let start = usize::try_from(shape.prefix.len()).ok()?;
        let end = bytes
            .len()
            .checked_sub(usize::try_from(shape.suffix.len()).ok()?)?;
        let body = bytes.get(start..end)?;
        let mut buf = [0u8; MAX_BODY_LEN];
        checked::copy_exact(buf.get_mut(..body.len())?, body)?;
        Some((buf, body.len()))
    }

    /// Longest `prefix + suffix` among transforms using `op`.
    /// The first `HEAD_LEN` bytes of the body of `word` under `op` (all of
    /// it if shorter) and the body length, without transforming the word:
    /// the identity and omit operations take a slice of the word, and the
    /// uppercase ones keep its length and change a character's bytes only
    /// (so the head depends only on the first `HEAD_LEN` bytes). Equal to
    /// [`Self::body`] where that is defined (checked by
    /// `heads_match_transformed_bodies`).
    pub(super) fn head(word: &[u8], op: u8) -> Option<([u8; HEAD_LEN], usize)> {
        let body = match op {
            OP_UPPER_FIRST | OP_UPPER_ALL => word,
            _ => Self::plain_body(word, op)?,
        };
        let n = body.len().min(HEAD_LEN);
        // Two bytes of slack, as uppercasing may write past the head.
        let mut out = [0u8; HEAD_LEN + 2];
        checked::copy_exact(out.get_mut(..n)?, body.get(..n)?)?;
        if op == OP_UPPER_FIRST {
            uppercase_at(&mut out, 0);
        } else if op == OP_UPPER_ALL {
            let mut at = 0usize;
            while at < n {
                at = at.saturating_add(uppercase_at(&mut out, at));
            }
        }
        let (head, _) = out.split_first_chunk::<HEAD_LEN>()?;
        Some((*head, body.len()))
    }

    /// The body of `word` under `op` when it is a slice of the word (the
    /// identity and omit operations); `None` for the uppercase operations.
    /// Equal to [`Self::body`] where that is defined (checked by
    /// `heads_match_transformed_bodies`).
    pub(super) fn plain_body(word: &[u8], op: u8) -> Option<&[u8]> {
        match op {
            OP_IDENTITY => Some(word),
            3..=11 => Some(
                word.get(usize::try_from(omitted(op)).ok()?..)
                    .unwrap_or(&[]),
            ),
            12..=20 => {
                let keep = word
                    .len()
                    .saturating_sub(usize::try_from(omitted(op)).ok()?);
                Some(word.get(..keep).unwrap_or(&[]))
            }
            _ => None,
        }
    }

    pub(super) fn max_affix(&self, op: u8) -> u32 {
        self.max_affix.get(usize::from(op)).copied().unwrap_or(0)
    }

    /// Heap bytes held.
    pub(super) fn heap_bytes(&self) -> usize {
        let shapes = self.shapes.capacity().saturating_mul(size_of::<Shape>());
        let prefixes = self.prefixes.capacity().saturating_mul(size_of::<Affix>());
        let groups = self
            .groups
            .capacity()
            .saturating_mul(size_of::<[u128; NUM_OPS]>());
        let suffixes = self
            .suffixes
            .capacity()
            .saturating_mul(size_of::<(Affix, u128)>());
        shapes
            .saturating_add(prefixes)
            .saturating_add(groups)
            .saturating_add(suffixes)
    }
}

/// Longest body a dictionary word can produce.
pub(super) const MAX_BODY_LEN: usize = 24;

/// Bytes of a body that a [`super::trie::Keep`] filter may look at.
pub(super) const HEAD_LEN: usize = 3;

const _: () = assert!(MAX_BODY_LEN == PROBE_LEN && MAX_WORD_LEN == 24);

/// Reserves room for `n` more elements, mapping failure to [`Error::AllocationFailed`].
pub(super) fn try_reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), Error> {
    v.try_reserve(n).map_err(|_| Error::AllocationFailed)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::as_conversions)]
mod tests {
    use super::*;

    /// Every dictionary word.
    fn all_words() -> impl Iterator<Item = (u32, &'static [u8])> {
        (krapfli::dictionary::MIN_WORD_LEN..=MAX_WORD_LEN).flat_map(|len| {
            let count = 1u32 << krapfli::dictionary::size_bits(len).unwrap();
            (0..count).map(move |index| (index, krapfli::dictionary::word(len, index).unwrap()))
        })
    }

    #[test]
    fn heads_match_transformed_bodies() {
        let t = Tables::new().unwrap();
        let mut checked = 0;
        for ((index, word), op) in all_words().flat_map(|w| (0..21u8).map(move |op| (w, op))) {
            // Where there is no body the caller skips the word either way.
            let Some((buf, n)) = t.body(word, op) else {
                continue;
            };
            let at = format!("word {index} of length {}, op {op}", word.len());
            let (head, body_len) = Tables::head(word, op).unwrap();
            assert_eq!(body_len, n, "{at}");
            let h = n.min(HEAD_LEN);
            assert_eq!(&head[..h], &buf[..h], "{at}");
            if let Some(plain) = Tables::plain_body(word, op) {
                assert_eq!(plain, &buf[..n], "{at}");
            }
            checked += 1;
        }
        assert!(checked > 13_504 * 19);
    }

    #[test]
    fn rfc_shapes() {
        let t = Tables::new().unwrap();
        let s = |id: u32| *t.shape(id).unwrap();
        assert_eq!(s(0).op, OP_IDENTITY);
        assert_eq!(s(9).op, OP_UPPER_FIRST);
        assert_eq!(s(44).op, OP_UPPER_ALL);
        assert_eq!(s(3).op, OP_OMIT_FIRST_BASE + 1);
        assert_eq!(s(54).op, OP_OMIT_FIRST_BASE + 9);
        assert_eq!(s(12).op, OP_OMIT_LAST_BASE + 1);
        assert_eq!(s(49).op, OP_OMIT_LAST_BASE + 1);
        assert_eq!(s(49).suffix.as_slice(), b"ing ");
        assert_eq!(s(73).prefix.as_slice(), b" the ");
        assert_eq!(s(73).suffix.as_slice(), b" of the ");
        assert_eq!(s(102).prefix.as_slice(), b"\xc2\xa0");
        assert_eq!(omitted(OP_OMIT_FIRST_BASE + 7), 7);
        assert_eq!(omitted(OP_OMIT_LAST_BASE + 9), 9);
        assert_eq!(omitted(OP_UPPER_ALL), 0);
    }

    #[test]
    fn groups_partition_transforms() {
        let t = Tables::new().unwrap();
        // Every transform id appears in exactly one group and one suffix class.
        let mut all = 0u128;
        for p in 0..t.prefixes().len() {
            for op in 0..u8::try_from(NUM_OPS).unwrap() {
                assert_eq!(all & t.group(p, op), 0);
                all |= t.group(p, op);
            }
        }
        assert_eq!(all, (1u128 << 121) - 1);
        assert!(t.heap_bytes() > 0);
    }

    #[test]
    fn suffix_masks() {
        let t = Tables::new().unwrap();
        let m = t.suffix_mask(b" of the cat");
        for id in [0u32, 1, 8, 73] {
            assert_ne!(m & bit(id), 0, "transform {id}");
        }
        assert_eq!(m & bit(5), 0);
        assert_eq!(t.suffix_mask(b""), t.empty_suffix);
    }

    /// The reference uppercasing by the lead byte: below 0xC0 one byte
    /// (flipping a lowercase ASCII letter), from 0xC0 two bytes (flipping
    /// bit 5 of the second), from 0xE0 three (flipping bit 2 of the third).
    #[test]
    fn uppercase_by_lead_byte() {
        let at = |bytes: [u8; 4], pos: usize| {
            let mut buf = bytes;
            let step = uppercase_at(&mut buf, pos);
            (step, buf)
        };
        assert_eq!(at([b'a', b'b', 0, 0], 0), (1, [b'A', b'b', 0, 0]));
        assert_eq!(at([b'b', b'a', 0, 0], 1), (1, [b'b', b'A', 0, 0]));
        assert_eq!(at([b'A', 0, 0, 0], 0), (1, [b'A', 0, 0, 0]));
        assert_eq!(at([0x00, b'a', 0, 0], 0), (1, [0x00, b'a', 0, 0]));
        assert_eq!(at([0xBF, 0x61, 0, 0], 0), (1, [0xBF, 0x61, 0, 0]));
        assert_eq!(at([0xC0, 0x61, 0x61, 0], 0), (2, [0xC0, 0x41, 0x61, 0]));
        assert_eq!(at([0xC3, 0xA9, 0x61, 0], 0), (2, [0xC3, 0x89, 0x61, 0]));
        assert_eq!(at([0xDF, 0xA0, 0x61, 0], 0), (2, [0xDF, 0x80, 0x61, 0]));
        assert_eq!(
            at([0xE0, 0x61, 0x61, 0x61], 0),
            (3, [0xE0, 0x61, 0x64, 0x61])
        );
        assert_eq!(
            at([0xE2, 0x82, 0xAC, 0x61], 0),
            (3, [0xE2, 0x82, 0xA9, 0x61])
        );
        assert_eq!(at([0x61, 0xC3, 0xA9, 0], 1), (2, [0x61, 0xC3, 0x89, 0]));
        // Past the end nothing is written.
        let mut empty = [0u8; 0];
        assert_eq!(uppercase_at(&mut empty, 0), 1);
    }

    /// The longest `prefix + suffix` of the transforms of each op, computed
    /// from the shapes: pinned for a few ops (2 is the largest identity
    /// affix, a prefix and suffix as in transform 73, ` the ` and ` of the `).
    #[test]
    fn max_affix_per_op() {
        let t = Tables::new().unwrap();
        for op in 0..u8::try_from(NUM_OPS).unwrap() {
            let want = (0..NUM_TRANSFORMS)
                .filter_map(|id| t.shape(id))
                .filter(|s| s.op == op)
                .map(|s| s.prefix.len() + s.suffix.len())
                .max()
                .unwrap_or(0);
            assert_eq!(t.max_affix(op), want, "op {op}");
        }
        assert_eq!(t.max_affix(OP_IDENTITY), 13);
        assert!(t.max_affix(OP_UPPER_FIRST) > 1);
        // No such op.
        assert_eq!(t.max_affix(200), 0);
    }

    #[test]
    fn heap_bytes_counts_every_table() {
        let t = Tables::new().unwrap();
        let shapes = NUM_TRANSFORMS as usize * size_of::<Shape>();
        let groups = t.prefixes().len() * size_of::<[u128; NUM_OPS]>();
        assert!(t.heap_bytes() >= shapes + groups, "{}", t.heap_bytes());
    }

    #[test]
    fn try_reserve_reports_failure() {
        let mut v: Vec<u8> = Vec::new();
        assert_eq!(try_reserve(&mut v, 10), Ok(()));
        assert!(v.capacity() >= 10);
        assert_eq!(
            try_reserve(&mut v, usize::MAX),
            Err(Error::AllocationFailed)
        );
        let mut wide: Vec<u64> = Vec::new();
        assert_eq!(
            try_reserve(&mut wide, usize::MAX / 2),
            Err(Error::AllocationFailed)
        );
    }
}
