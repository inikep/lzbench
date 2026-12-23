// SPDX-License-Identifier: MIT
//! Exhaustive static dictionary match enumeration.
//!
//! [`DictIndex::matches_at`] lists every RFC 7932 static dictionary
//! reference (all 13,504 words under all 121 transforms) whose output equals
//! the input at a position. The reference C encoder searches only 113 of the
//! transforms (never the omit-first family), requires dictionary matches to
//! beat the best LZ match, and keeps one candidate per length; this module
//! has none of those restrictions.
//!
//! # Lengths and distances
//!
//! A dictionary reference is a command with copy length `copy_len` (the
//! dictionary word length, 4..=24) and a distance beyond the current maximum
//! backward distance. Its output is the transformed word, whose length
//! [`DictMatch::len`] may differ from `copy_len`: the input position advances
//! by `len`, while the command encodes `copy_len`. The distance to encode is
//! `max_distance + 1 + word_offset`, where `max_distance` is the decoder's
//! maximum backward distance at that output position, `min(position,
//! 2^window_bits - 16)`.
//!
//! # Index
//!
//! Every transform is `prefix + op(word) + suffix` with one of 9 distinct
//! prefixes and 46 distinct suffixes (both counts include the empty one), and
//! 20 body operations (identity, two uppercase forms, eight omit-first and
//! nine omit-last amounts). The index is a trie over the distinct bodies
//! `op(word)` (294,003 nodes; about 4.3 MiB for the whole index)
//! plus per-(prefix, op) and per-suffix transform bit masks. A query strips
//! each prefix that matches, walks the trie along the input, and at each body
//! end intersects the transforms allowed for (prefix, op) with those whose
//! suffix follows in the input. The body decomposition is derived from
//! [`krapfli::transform::apply`], so the index reproduces the reference
//! decoder exactly, including its simplified UTF-8 uppercasing.

mod adapter;
mod shape;
mod table;
mod trie;

pub(crate) use table::DictTable;

use std::sync::OnceLock;

use krapfli::dictionary;

use crate::Error;
use shape::Tables;
use trie::{BodyTrie, ROOT};

/// Shortest match reported, in input bytes. Shorter dictionary references
/// cost far more bits than the literals they replace.
pub const MIN_MATCH_LEN: u32 = 3;

/// 64-bit words of a bit set over all 3-byte strings.
const TRIGRAM_WORDS: usize = 1 << 18;

fn trigram(a: u8, b: u8, c: u8) -> usize {
    (usize::from(a) << 16) | (usize::from(b) << 8) | usize::from(c)
}

/// One static dictionary reference matching the input.
///
/// Field order gives the derived ordering: by `len`, then `copy_len`, then `word_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DictMatch {
    /// Input bytes covered: the length of the transformed word, which is how
    /// far the position advances. At least [`MIN_MATCH_LEN`].
    pub len: u32,
    /// Copy length to encode in the command: the dictionary word length, 4..=24.
    pub copy_len: u32,
    /// `(transform_id << size_bits(copy_len)) | word_index`. The stream
    /// distance is `max_distance + 1 + word_offset` (see the module docs).
    pub word_offset: u32,
}

impl DictMatch {
    /// The transform id, 0..=120.
    #[must_use]
    pub fn transform_id(&self) -> u32 {
        let bits = dictionary::size_bits(self.copy_len).unwrap_or(0);
        self.word_offset.checked_shr(bits).unwrap_or(0)
    }

    /// Index of the word among the words of length `copy_len`.
    #[must_use]
    pub fn word_index(&self) -> u32 {
        let bits = dictionary::size_bits(self.copy_len).unwrap_or(0);
        let mask = 1u32
            .checked_shl(bits)
            .map_or(u32::MAX, |m| m.wrapping_sub(1));
        self.word_offset & mask
    }

    /// Distance to encode when the decoder's maximum backward distance is
    /// `max_distance`; `None` on overflow.
    #[must_use]
    pub fn distance(&self, max_distance: u32) -> Option<u32> {
        max_distance.checked_add(1)?.checked_add(self.word_offset)
    }
}

/// Index over all transformed dictionary words.
#[derive(Debug)]
pub struct DictIndex {
    tables: Tables,
    trie: BodyTrie,
}

impl DictIndex {
    /// Builds the index (about 35 ms in release builds).
    ///
    /// # Errors
    /// [`Error::AllocationFailed`] if memory cannot be reserved, or
    /// [`Error::InvariantViolated`] if the core transform table has an
    /// unexpected shape.
    pub fn new() -> Result<Self, Error> {
        let tables = Tables::new()?;
        let trie = BodyTrie::build(&tables, MIN_MATCH_LEN, None)?;
        Ok(Self { tables, trie })
    }

    /// An index with only the bodies that can match somewhere in `data`:
    /// [`Self::matches_at`] on `data` gives exactly the matches of the full
    /// index. A body is kept only if each of its 3-byte substrings occurs in
    /// `data` (otherwise the body cannot occur there), so for small inputs
    /// the build is much cheaper.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn for_data(data: &[u8]) -> Result<Self, Error> {
        let mut seen = Vec::new();
        seen.try_reserve_exact(TRIGRAM_WORDS)
            .map_err(|_| Error::AllocationFailed)?;
        seen.resize(TRIGRAM_WORDS, 0u64);
        for (i, a) in data.iter().enumerate() {
            let Some([b, c]) = data.get(i.saturating_add(1)..i.saturating_add(3)) else {
                break;
            };
            let t = trigram(*a, *b, *c);
            if let Some(w) = seen.get_mut(t >> 6) {
                *w |= 1u64 << (t & 63);
            }
        }
        let keep = |body: &[u8]| {
            (0..body.len()).all(|i| match body.get(i..i.saturating_add(3)) {
                Some([a, b, c]) => {
                    let t = trigram(*a, *b, *c);
                    seen.get(t >> 6)
                        .is_some_and(|w| w & (1u64 << (t & 63)) != 0)
                }
                _ => true,
            })
        };
        let tables = Tables::new()?;
        let trie = BodyTrie::build(&tables, MIN_MATCH_LEN, Some(&keep))?;
        Ok(Self { tables, trie })
    }

    /// A process-wide index built on first use.
    ///
    /// # Errors
    /// As [`Self::new`]; a failed build is remembered and returned again.
    pub fn shared() -> Result<&'static Self, Error> {
        static SHARED: OnceLock<Result<DictIndex, Error>> = OnceLock::new();
        SHARED.get_or_init(Self::new).as_ref().map_err(Clone::clone)
    }

    /// Appends to `out` the dictionary matches at `data[pos..]`, keeping for
    /// each distinct (`len`, `copy_len`) only the smallest `word_offset` (the
    /// smallest distance: with equal `copy_len`, a smaller offset never needs
    /// more distance extra bits). The appended matches are sorted by (`len`,
    /// `copy_len`); existing contents of `out` are left untouched. Matches
    /// never extend past the end of `data`; `pos >= data.len()` appends nothing.
    pub fn matches_at(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>) {
        let start = out.len();
        self.collect(data, pos, &mut |m| out.push(m));
        sort_dedup_tail(out, start, |m| (m.len, m.copy_len, m.word_offset), true);
    }

    /// Like [`Self::matches_at`] but keeps one match per (`len`, `copy_len`,
    /// transform), each with the smallest word index; sorted by (`len`,
    /// `copy_len`, `word_offset`). Useful when the distance code statistics
    /// favor a particular distance bucket.
    pub fn matches_at_per_transform(&self, data: &[u8], pos: usize, out: &mut Vec<DictMatch>) {
        let start = out.len();
        self.collect(data, pos, &mut |m| out.push(m));
        sort_dedup_tail(out, start, |m| (m.len, m.copy_len, m.word_offset), false);
    }

    /// Heap memory held by the index, in bytes.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.tables
            .heap_bytes()
            .saturating_add(self.trie.heap_bytes())
    }

    /// Number of trie nodes (for statistics).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.trie.node_count()
    }

    /// Passes every match at `pos` to `sink`: one per (`len`, `copy_len`,
    /// transform), in no particular order.
    fn collect<S: FnMut(DictMatch)>(&self, data: &[u8], pos: usize, sink: &mut S) {
        let Some(rest) = data.get(pos..) else {
            return;
        };
        for (prefix_id, prefix) in self.tables.prefixes().iter().enumerate() {
            if let Some(after) = rest.strip_prefix(prefix.as_slice()) {
                self.walk(prefix_id, prefix.len(), after, sink);
            }
        }
    }

    /// Walks the body trie along `input` (which follows a matched prefix).
    fn walk<S: FnMut(DictMatch)>(
        &self,
        prefix_id: usize,
        prefix_len: u32,
        input: &[u8],
        sink: &mut S,
    ) {
        let mut node = ROOT;
        for (body_len, &byte) in (1u32..).zip(input.iter().take(shape::MAX_BODY_LEN)) {
            let Some(next) = self.trie.child(node, byte) else {
                return;
            };
            node = next;
            let entries = self.trie.entries(node);
            let allowed = entries
                .iter()
                .fold(0u128, |acc, e| acc | self.tables.group(prefix_id, e.op));
            if allowed == 0 {
                continue;
            }
            let tail = input.get(usz(body_len)..).unwrap_or(&[]);
            let suffixes = self.tables.suffix_mask(tail);
            for entry in entries {
                let mask = self.tables.group(prefix_id, entry.op) & suffixes;
                let head = Head {
                    prefix_len,
                    body_len,
                    op: entry.op,
                    index: entry.index,
                };
                self.emit(head, mask, sink);
            }
        }
    }

    /// Emits one match per transform in `mask`.
    fn emit<S: FnMut(DictMatch)>(&self, head: Head, mut mask: u128, sink: &mut S) {
        let copy_len = head.body_len.saturating_add(shape::omitted(head.op));
        let Some(bits) = dictionary::size_bits(copy_len) else {
            return;
        };
        let base = head.prefix_len.saturating_add(head.body_len);
        while mask != 0 {
            let id = mask.trailing_zeros();
            mask &= mask.wrapping_sub(1);
            let len = base.saturating_add(self.tables.suffix_len(id));
            let Some(high) = id.checked_shl(bits) else {
                continue;
            };
            if len >= MIN_MATCH_LEN {
                sink(DictMatch {
                    len,
                    copy_len,
                    word_offset: high | u32::from(head.index),
                });
            }
        }
    }
}

/// A matched prefix and body, before the suffix is chosen.
#[derive(Debug, Clone, Copy)]
struct Head {
    prefix_len: u32,
    body_len: u32,
    op: u8,
    index: u16,
}

/// Sorts `out[start..]` by `key`; with `dedup`, then keeps only the first
/// element of each run with equal (key.0, key.1).
fn sort_dedup_tail<T: Copy>(
    out: &mut Vec<T>,
    start: usize,
    key: impl Fn(&T) -> (u32, u32, u32),
    dedup: bool,
) {
    let Some(tail) = out.get_mut(start..) else {
        return;
    };
    tail.sort_unstable_by_key(&key);
    if !dedup {
        return;
    }
    let mut write = start;
    let mut last = None;
    for read in start..out.len() {
        let Some(&item) = out.get(read) else {
            break;
        };
        let (a, b, _) = key(&item);
        if last == Some((a, b)) {
            continue;
        }
        last = Some((a, b));
        if let Some(slot) = out.get_mut(write) {
            *slot = item;
        }
        write = write.saturating_add(1);
    }
    out.truncate(write);
}

fn usz(x: u32) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::as_conversions)]
mod tests {
    use super::*;

    #[test]
    fn index_for_data_finds_the_same_matches() {
        let data = b"The time of the Window, and THE people: <div class=\"x\">Hello World</div> \
            ime e. the ok, \xc3\xa9t\xc3\xa9 an";
        let full = DictIndex::shared().unwrap();
        let part = DictIndex::for_data(data).unwrap();
        let mut found = 0;
        for pos in 0..data.len() {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            full.matches_at(data, pos, &mut a);
            part.matches_at(data, pos, &mut b);
            assert_eq!(a, b, "position {pos}");
            found += a.len();
        }
        assert!(found > 50, "{found}");
    }

    #[test]
    fn finds_simple_words() {
        let index = DictIndex::new().unwrap();
        let mut out = Vec::new();
        index.matches_at(b"time ", 0, &mut out);
        assert!(out.contains(&DictMatch {
            len: 4,
            copy_len: 4,
            word_offset: 0
        }));
        assert!(out.contains(&DictMatch {
            len: 5,
            copy_len: 4,
            word_offset: 1 << 10
        }));
        let m = out.iter().find(|m| m.len == 5 && m.copy_len == 4).unwrap();
        assert_eq!((m.transform_id(), m.word_index()), (1, 0));
        assert_eq!(m.distance(100), Some(101 + 1024));
        assert_eq!(m.distance(u32::MAX), None);
        let before = out.clone();
        index.matches_at(b"time ", 9, &mut out);
        assert_eq!(out, before);
        out.clear();
        index.matches_at(b"time ", 9, &mut out);
        assert_eq!(out, []);
        assert!(index.heap_bytes() > 0 && index.node_count() > 0);
        assert!(DictIndex::shared().is_ok());
    }

    #[test]
    fn trigram_is_the_big_endian_value_of_three_bytes() {
        assert_eq!(trigram(0, 0, 0), 0);
        assert_eq!(trigram(1, 2, 3), 0x01_0203);
        assert_eq!(trigram(0x80, 0, 1), 0x80_0001);
        assert_eq!(trigram(0xff, 0xff, 0xff), 0xff_ffff);
        assert!(trigram(0xff, 0xff, 0xff) < TRIGRAM_WORDS * 64);
    }

    #[test]
    fn index_for_data_leaves_out_bodies_the_data_cannot_hold() {
        // No trigram occurs in empty data, so only the trie root is left.
        let empty = DictIndex::for_data(b"").unwrap();
        let full = DictIndex::shared().unwrap();
        let one_word = DictIndex::for_data(b"time").unwrap();
        assert_eq!(empty.node_count(), 1);
        assert!(one_word.node_count() > 1);
        assert!(one_word.node_count() < full.node_count() / 100);
        assert!(full.node_count() > 10_000, "{}", full.node_count());
        assert!(one_word.heap_bytes() < full.heap_bytes() / 2);
        assert!(full.heap_bytes() > 100_000, "{}", full.heap_bytes());
    }
}
