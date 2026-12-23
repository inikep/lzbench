// SPDX-License-Identifier: MIT
//! A trie over every distinct transformed body `op(word)`.
//!
//! Bodies are the transformed words without their prefix and suffix: the
//! word itself, its two uppercase forms, and the words with up to nine bytes
//! omitted at the front or back. A terminal node lists, for each operation
//! producing that body, the smallest word index doing so (all words producing
//! one body under one operation have the same length, so the smallest index
//! gives the smallest stream distance for every transform using that
//! operation).
//!
//! The trie is built from the sorted bodies and stored in compressed sparse
//! row form: node `n` owns `labels[edge_start[n]..edge_start[n + 1]]`
//! (ascending) with matching `targets`, and
//! `entries[entry_start[n]..entry_start[n + 1]]`.

use krapfli::dictionary::{self, MAX_WORD_LEN, MIN_WORD_LEN};

use super::shape::{HEAD_LEN, MAX_BODY_LEN, NUM_OPS, Tables, try_reserve};
use crate::Error;
use crate::checked;

/// The root node id.
pub(super) const ROOT: u32 = 0;
/// Upper bound on the number of dictionary words (13,504 in RFC 7932).
const MAX_WORDS: usize = 13_504;
/// Total bytes of all dictionary words.
const DICT_BYTES: usize = 122_784;
/// Children counts up to this use a linear scan.
const LINEAR_SCAN: usize = 8;

/// One (operation, smallest word index) pair at a terminal node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Entry {
    /// Body operation code.
    pub(super) op: u8,
    /// Smallest index of a word producing the body under `op`.
    pub(super) index: u16,
}

/// A body before trie construction: bytes `arena[start..start + len]`.
#[derive(Debug, Clone, Copy)]
struct Body {
    /// The first 8 bytes, big-endian and zero-padded: orders most bodies
    /// without comparing their bytes.
    key: u64,
    start: u32,
    len: u8,
    op: u8,
    index: u16,
}

/// Big-endian value of the first 8 bytes of `s`, zero-padded.
fn sort_key(s: &[u8]) -> u64 {
    let mut b = [0u8; 8];
    for (d, &x) in b.iter_mut().zip(s) {
        *d = x;
    }
    u64::from_be_bytes(b)
}

/// The body trie.
#[derive(Debug)]
pub(super) struct BodyTrie {
    root: [u32; 256],
    edge_start: Vec<u32>,
    labels: Vec<u8>,
    targets: Vec<u32>,
    entry_start: Vec<u32>,
    entries: Vec<Entry>,
}

fn usz(x: u32) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

fn bytes_of(arena: &[u8], b: Body) -> &[u8] {
    let start = usz(b.start);
    arena
        .get(start..start.saturating_add(usize::from(b.len)))
        .unwrap_or(&[])
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Which bodies an index keeps. A body is first offered by its first
/// [`HEAD_LEN`] bytes (all of it if shorter) and, if accepted, in full; a
/// filter that rejects a head must reject every body starting with it.
pub(super) type Keep<'a> = Option<&'a dyn Fn(&[u8]) -> bool>;

/// Generates every useful body of every dictionary word (that `keep` accepts).
fn collect_bodies(
    tables: &Tables,
    min_len: u32,
    keep: Keep<'_>,
) -> Result<(Vec<u8>, Vec<Body>), Error> {
    let mut arena = Vec::new();
    try_reserve(&mut arena, DICT_BYTES.saturating_mul(NUM_OPS))?;
    let mut bodies = Vec::new();
    try_reserve(&mut bodies, MAX_WORDS.saturating_mul(NUM_OPS))?;
    for len in MIN_WORD_LEN..=MAX_WORD_LEN {
        let bits = dictionary::size_bits(len).ok_or(Error::InvariantViolated("word length"))?;
        let count = 1u32.checked_shl(bits).unwrap_or(0);
        for index in 0..count {
            let word = dictionary::word(len, index).ok_or(Error::InvariantViolated("word"))?;
            let index = u16::try_from(index).map_err(|_| Error::InvariantViolated("index"))?;
            add_word_bodies(
                tables,
                (min_len, keep),
                word,
                index,
                (&mut arena, &mut bodies),
            )?;
        }
    }
    Ok((arena, bodies))
}

/// Appends the bodies of one word.
fn add_word_bodies(
    tables: &Tables,
    (min_len, keep): (u32, Keep<'_>),
    word: &[u8],
    index: u16,
    (arena, bodies): (&mut Vec<u8>, &mut Vec<Body>),
) -> Result<(), Error> {
    for op in (0u8..).take(NUM_OPS) {
        // The length and head of a body are cheap to compute: reject before
        // transforming the word. `keep` reads only the head.
        let (head, len) = Tables::head(word, op).ok_or(Error::InvariantViolated("op"))?;
        let len32 = u32::try_from(len).map_err(|_| Error::InvariantViolated("body"))?;
        // Empty bodies cannot be found by a trie walk; no RFC 7932 transform
        // turns an empty body into a match of `min_len` bytes or more.
        if len == 0 || len32.saturating_add(tables.max_affix(op)) < min_len {
            continue;
        }
        let head = head.get(..len.min(HEAD_LEN)).unwrap_or(&[]);
        if keep.is_some_and(|k| !k(head)) {
            continue;
        }
        let upper: [u8; MAX_BODY_LEN];
        let bytes = if let Some(plain) = Tables::plain_body(word, op) {
            plain
        } else if let Some((buf, n)) = tables.body(word, op) {
            upper = buf;
            upper.get(..n).unwrap_or(&[])
        } else {
            continue;
        };
        if keep.is_some_and(|k| !k(bytes)) {
            continue;
        }
        let body_len = bytes.len();
        let start = u32::try_from(arena.len()).map_err(|_| Error::AllocationFailed)?;
        try_reserve(arena, body_len)?;
        arena.extend_from_slice(bytes);
        try_reserve(bodies, 1)?;
        bodies.push(Body {
            key: sort_key(bytes),
            start,
            len: u8::try_from(body_len).map_err(|_| Error::InvariantViolated("body"))?,
            op,
            index,
        });
    }
    Ok(())
}

/// Start offsets for `n` rows from row keys sorted ascending (CSR form).
fn row_starts(keys: impl Iterator<Item = u32>, n: usize) -> Result<Vec<u32>, Error> {
    let mut starts = Vec::new();
    try_reserve(&mut starts, n.saturating_add(1))?;
    let mut i = 0u32;
    for key in keys {
        while starts.len() <= usz(key) {
            starts.push(i);
        }
        i = i.checked_add(1).ok_or(Error::AllocationFailed)?;
    }
    while starts.len() <= n {
        starts.push(i);
    }
    Ok(starts)
}

/// The edges grouped by parent, keeping their order within a parent (edges
/// of one parent are created in ascending label order, so this equals
/// sorting by (parent, label)).
fn by_parent(edges: &[(u32, u8, u32)], nodes: usize) -> Result<Vec<(u32, u8, u32)>, Error> {
    let mut next = Vec::new();
    try_reserve(&mut next, nodes.saturating_add(1))?;
    next.resize(nodes.saturating_add(1), 0usize);
    for e in edges {
        if let Some(c) = next.get_mut(usz(e.0).saturating_add(1)) {
            *c = c.saturating_add(1);
        }
    }
    let mut acc = 0usize;
    for c in &mut next {
        acc = acc.saturating_add(*c);
        *c = acc;
    }
    let mut out = Vec::new();
    try_reserve(&mut out, edges.len())?;
    out.resize(edges.len(), (0, 0, 0));
    for &e in edges {
        let slot = next
            .get_mut(usz(e.0))
            .ok_or(Error::InvariantViolated("edge"))?;
        *out.get_mut(*slot).ok_or(Error::InvariantViolated("edge"))? = e;
        *slot = slot.saturating_add(1);
    }
    Ok(out)
}

/// Edges and terminal records produced from the sorted bodies.
struct Built {
    nodes: usize,
    edges: Vec<(u32, u8, u32)>,
    records: Vec<(u32, Entry)>,
}

/// Creates the trie nodes from bodies sorted by (bytes, op, index).
fn link(arena: &[u8], bodies: &[Body]) -> Result<Built, Error> {
    let mut prev: &[u8] = &[];
    let mut edge_count = 0usize;
    for b in bodies {
        let s = bytes_of(arena, *b);
        edge_count = edge_count.saturating_add(s.len().saturating_sub(common_prefix(prev, s)));
        prev = s;
    }
    let mut built = Built {
        nodes: edge_count.saturating_add(1),
        edges: Vec::new(),
        records: Vec::new(),
    };
    try_reserve(&mut built.edges, edge_count)?;
    try_reserve(&mut built.records, bodies.len())?;
    let mut path = [ROOT; MAX_BODY_LEN + 1];
    let mut next = 1u32;
    prev = &[];
    for b in bodies {
        let s = bytes_of(arena, *b);
        for depth in common_prefix(prev, s)..s.len() {
            let parent = path.get(depth).copied().unwrap_or(ROOT);
            let label = s.get(depth).copied().unwrap_or(0);
            built.edges.push((parent, label, next));
            if let Some(slot) = path.get_mut(depth.saturating_add(1)) {
                *slot = next;
            }
            next = next.checked_add(1).ok_or(Error::AllocationFailed)?;
        }
        let node = path.get(s.len()).copied().unwrap_or(ROOT);
        built.records.push((
            node,
            Entry {
                op: b.op,
                index: b.index,
            },
        ));
        prev = s;
    }
    Ok(built)
}

impl BodyTrie {
    /// Builds the trie of every body that can yield a match of `min_len` bytes or more.
    pub(super) fn build(tables: &Tables, min_len: u32, keep: Keep<'_>) -> Result<Self, Error> {
        let (arena, mut bodies) = collect_bodies(tables, min_len, keep)?;
        checked::sort_unstable_by_total(&mut bodies, |a, b| {
            let order = a
                .key
                .cmp(&b.key)
                .then_with(|| bytes_of(&arena, *a).cmp(bytes_of(&arena, *b)));
            order.then(a.op.cmp(&b.op)).then(a.index.cmp(&b.index))
        });
        let mut built = link(&arena, &bodies)?;
        drop(bodies);
        drop(arena);
        built.edges = by_parent(&built.edges, built.nodes)?;
        // Records are in node order already; keep the smallest index per (node, op).
        built
            .records
            .dedup_by(|b, a| a.0 == b.0 && a.1.op == b.1.op);
        let mut trie = Self {
            root: [0; 256],
            edge_start: row_starts(built.edges.iter().map(|e| e.0), built.nodes)?,
            labels: Vec::new(),
            targets: Vec::new(),
            entry_start: row_starts(built.records.iter().map(|r| r.0), built.nodes)?,
            entries: Vec::new(),
        };
        try_reserve(&mut trie.labels, built.edges.len())?;
        try_reserve(&mut trie.targets, built.edges.len())?;
        try_reserve(&mut trie.entries, built.records.len())?;
        for &(parent, label, child) in &built.edges {
            trie.labels.push(label);
            trie.targets.push(child);
            if parent == ROOT
                && let Some(slot) = trie.root.get_mut(usize::from(label))
            {
                *slot = child;
            }
        }
        trie.entries.extend(built.records.iter().map(|r| r.1));
        Ok(trie)
    }

    fn row(starts: &[u32], node: u32) -> (usize, usize) {
        let n = usz(node);
        let start = starts.get(n).copied().map_or(0, usz);
        let end = starts.get(n.saturating_add(1)).copied().map_or(0, usz);
        (start, end)
    }

    /// Child of `node` along `byte`.
    pub(super) fn child(&self, node: u32, byte: u8) -> Option<u32> {
        if node == ROOT {
            let child = self.root.get(usize::from(byte)).copied()?;
            return (child != ROOT).then_some(child);
        }
        let (start, end) = Self::row(&self.edge_start, node);
        let labels = self.labels.get(start..end)?;
        let at = if labels.len() <= LINEAR_SCAN {
            labels.iter().position(|&l| l == byte)?
        } else {
            labels.binary_search(&byte).ok()?
        };
        self.targets.get(start.checked_add(at)?).copied()
    }

    /// Entries of `node` (empty unless the node ends a body).
    pub(super) fn entries(&self, node: u32) -> &[Entry] {
        let (start, end) = Self::row(&self.entry_start, node);
        self.entries.get(start..end).unwrap_or(&[])
    }

    /// Number of nodes.
    pub(super) fn node_count(&self) -> usize {
        self.edge_start.len().saturating_sub(1)
    }

    /// Heap bytes held.
    pub(super) fn heap_bytes(&self) -> usize {
        let words = self
            .edge_start
            .capacity()
            .saturating_add(self.targets.capacity())
            .saturating_add(self.entry_start.capacity());
        words
            .saturating_mul(4)
            .saturating_add(self.labels.capacity())
            .saturating_add(self.entries.capacity().saturating_mul(size_of::<Entry>()))
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(clippy::arithmetic_side_effects, clippy::as_conversions)]
mod tests {
    use super::*;

    fn lookup(trie: &BodyTrie, s: &[u8]) -> Option<u32> {
        s.iter().try_fold(ROOT, |n, &b| trie.child(n, b))
    }

    #[test]
    fn finds_words_and_bodies() {
        let tables = Tables::new().unwrap();
        let trie = BodyTrie::build(&tables, 3, None).unwrap();
        let time = lookup(&trie, b"time").unwrap();
        assert!(trie.entries(time).contains(&Entry { op: 0, index: 0 }));
        let upper = lookup(&trie, b"TIME").unwrap();
        assert!(trie.entries(upper).iter().any(|e| e.op == 2));
        // "ime" is omit-first-1 of "time" (and possibly of other words).
        let ime = lookup(&trie, b"ime").unwrap();
        assert!(trie.entries(ime).iter().any(|e| e.op == 3));
        assert!(lookup(&trie, b"qqq").is_none());
        assert!(trie.node_count() > 100_000);
        // Every node has an edge start of 4 bytes.
        assert!(trie.heap_bytes() >= 4 * trie.node_count());
    }

    #[test]
    fn sort_key_is_the_big_endian_prefix() {
        assert_eq!(sort_key(b""), 0);
        assert_eq!(sort_key(b"ab"), 0x6162_0000_0000_0000);
        assert_eq!(sort_key(b"abcdefghij"), 0x6162_6364_6566_6768);
    }

    #[test]
    fn csr_rows() {
        assert_eq!(
            row_starts([0u32, 0, 2].into_iter(), 3).unwrap(),
            vec![0, 2, 2, 3]
        );
        assert_eq!(row_starts(std::iter::empty(), 2).unwrap(), vec![0, 0, 0]);
    }
}
