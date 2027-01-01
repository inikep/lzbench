//! Match-length search of the optimal parser's DP: length limits, the ranges known to
//! repeat, and the replay budget.

use super::*;

/// Table of a normal search (8 KiB): rows picked by distance, two slots each. The repeat
/// matches and the look-ahead past their end ask in turn for two ranges of one distance,
/// so each keeps a slot of its own.
const ROW_BITS: u32 = 8;
const SLOTS: usize = 2 << ROW_BITS;

/// Equal bytes that settle a normal search whatever comes after them: one more than the
/// DP's longest fixed limit (1022), to tell whether the limit cut the match.
const REACH: usize = 1023;

/// Bytes a range grows by, at least, when a search comes near its unexplored end.
const AHEAD: usize = 1024;

/// A stretch that repeats: `src[p] == src[p - distance]` for every `p` in `first..last`.
#[derive(Clone, Copy, Default)]
#[repr(align(16))]
pub(super) struct MatchRange {
    /// Zero in an empty slot.
    distance: u32,
    first: u32,
    last: u32,
    /// Normal search: the range alone gives the match length from each of the `span`
    /// positions that start at `first`. All of them (`last - first`) when the repeat is
    /// known to stop at `last`, else those with `REACH` equal bytes ahead.
    span: u32,
}

const _: () = assert!(core::mem::size_of::<MatchRange>() == 16);

impl MatchRange {
    /// Whether the repeat may go on past `last`.
    fn is_open(&self) -> bool {
        self.span < self.last - self.first
    }
}

/// The searches of one parse. The ranges hold for the bytes they were found in: every call
/// must pass the same `src`.
pub(super) struct OptSearch {
    /// Fast DP can jump to the end of a normal match the finder skipped.
    pub(super) skip_len: u32,
    pub(super) remaining: u64,
    pub(super) changed: bool,
    pub(super) exhausted: bool,
    /// Sized by the caller for a replay, on first use by a normal search.
    pub(super) ranges: Vec<MatchRange>,
}

impl OptSearch {
    pub(super) fn new(remaining: u64, range_slots: usize) -> Self {
        Self {
            skip_len: u32::MAX,
            remaining,
            changed: false,
            exhausted: false,
            ranges: vec![MatchRange::default(); range_slots],
        }
    }

    /// Common-prefix length of `src[a_off..]` and `src[b_off..end_off]`, capped at
    /// `normal_limit` (plus the replay budget when `REPLAY`).
    ///
    /// # Safety
    /// `a_off < b_off <= end_off <= src.len()`.
    #[inline(always)]
    pub(super) unsafe fn match_len<const REPLAY: bool>(
        &mut self,
        src: &[u8],
        a_off: usize,
        b_off: usize,
        end_off: usize,
        normal_limit: usize,
    ) -> usize {
        debug_assert!(a_off < b_off && b_off <= end_off && end_off <= src.len());
        let available = end_off - b_off;
        let distance = b_off - a_off;
        let src_ptr = src.as_ptr();
        if REPLAY {
            let normal = available.min(normal_limit);
            let idx = (distance.wrapping_mul(2654435761usize) >> 20) & (self.ranges.len() - 1);
            let range = self.ranges[idx];
            if range.distance as usize == distance
                && range.first as usize <= b_off
                && b_off <= range.last as usize
            {
                // A range found up to the block's end can pass a DP window's end.
                return (range.last as usize - b_off).min(available);
            }
            let limit = normal + ((available - normal) as u64).min(self.remaining) as usize;
            // SAFETY: `limit <= available`, so `b_off..b_off + limit` lies within
            // `b_off..end_off <= src.len()`, and `a_off + limit < b_off + limit` (contract).
            let len = unsafe {
                match_len_fast(
                    src_ptr.add(a_off),
                    src_ptr.add(b_off),
                    src_ptr.add(b_off + limit),
                )
            };
            if len > normal {
                self.remaining -= (len - normal) as u64;
            }
            if len == limit && len < available && src[a_off + len] == src[b_off + len] {
                self.exhausted = true;
            }
            if !self.exhausted && len > normal {
                self.ranges[idx] = MatchRange {
                    distance: distance as u32,
                    first: b_off as u32,
                    last: (b_off + len) as u32,
                    span: 0,
                };
            }
            len
        } else {
            // Most repeats end within 8 bytes: they need no table.
            let diff = if available >= 8 {
                // SAFETY: `b_off + 8 <= end_off <= src.len()` and `a_off < b_off` (contract).
                unsafe { load_u64_le(src_ptr.add(a_off)) ^ load_u64_le(src_ptr.add(b_off)) }
            } else {
                0
            };
            let len = if diff != 0 {
                (diff.trailing_zeros() >> 3) as usize
            } else {
                (self.repeat_end(src, distance, b_off, end_off, normal_limit) - b_off)
                    .min(available)
            };
            debug_assert_eq!(
                len.min(normal_limit.saturating_add(1)),
                equal_bytes(
                    src,
                    distance,
                    b_off,
                    b_off + available.min(normal_limit.saturating_add(1))
                ),
                "repeat at distance {distance} from {b_off}"
            );
            if len > normal_limit {
                self.changed = true;
                return normal_limit;
            }
            len
        }
    }

    /// Slot of a normal search. Bit 9 tells the DP's two fixed limits apart: 1022 for a
    /// repeat match, 510 for the look-ahead. The slot changes what a search costs, never
    /// what it finds.
    #[inline(always)]
    fn slot(distance: usize, normal_limit: usize) -> usize {
        let row = (distance as u32).wrapping_mul(2654435761) >> (32 - ROW_BITS);
        2 * row as usize + ((normal_limit >> 9) & 1)
    }

    /// Where the repeat at `distance` stops from `pos` on, or else a position it reaches
    /// that is `end_off`, past it, or more than `normal_limit` bytes after `pos`.
    #[inline(always)]
    fn repeat_end(
        &mut self,
        src: &[u8],
        distance: usize,
        pos: usize,
        end_off: usize,
        normal_limit: usize,
    ) -> usize {
        let slot = Self::slot(distance, normal_limit);
        if let Some(range) = self.ranges.get(slot)
            && range.distance == distance as u32
            && normal_limit < REACH
            && (pos as u32).wrapping_sub(range.first) < range.span
        {
            return range.last as usize;
        }
        let need = if normal_limit < end_off - pos {
            pos + normal_limit + 1
        } else {
            end_off
        };
        self.explore(src, distance, pos, need, slot)
    }

    /// `repeat_end` when bytes have to be compared, up to `need` at least: on from the end
    /// of the range in `slot` if that one holds `pos`, else from `pos`, in its place.
    #[cold]
    #[inline(never)]
    fn explore(
        &mut self,
        src: &[u8],
        distance: usize,
        pos: usize,
        need: usize,
        slot: usize,
    ) -> usize {
        // Too few bytes to be worth a slot, or positions past the 32 bits of a range.
        if need - pos < 8 || src.len() > u32::MAX as usize {
            return pos + equal_bytes(src, distance, pos, need);
        }
        if self.ranges.len() < SLOTS {
            self.ranges.resize(SLOTS, MatchRange::default());
        }
        let range = &mut self.ranges[slot];
        let (first, last) = (range.first as usize, range.last as usize);
        let known = range.distance as usize == distance && (first..last).contains(&pos);
        if known && !range.is_open() {
            return last;
        }
        let (first, from, to) = if known {
            // The DP walks through a long repeat: explore it once, piece by piece.
            (first, last, need.max(last + AHEAD).min(src.len()))
        } else {
            (pos, pos, need)
        };
        let last = from + equal_bytes(src, distance, from, to);
        let len = last - first;
        let open = last == to && to < src.len();
        *range = MatchRange {
            distance: distance as u32,
            first: first as u32,
            last: last as u32,
            span: if open {
                (len + 1).saturating_sub(REACH)
            } else {
                len
            } as u32,
        };
        last
    }
}

/// Bytes of `src[from..to]` equal to those `distance` before them, up to the first that
/// differs.
fn equal_bytes(src: &[u8], distance: usize, from: usize, to: usize) -> usize {
    let (a, b) = (&src[from - distance..to - distance], &src[from..to]);
    // SAFETY: `match_len_fast` reads within `b` and as many bytes of `a`, which is as long.
    unsafe { match_len_fast(a.as_ptr(), b.as_ptr(), b.as_ptr().add(b.len())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normal search before it kept ranges, verbatim: every answer must equal its own.
    fn reference(
        changed: &mut bool,
        src: &[u8],
        a_off: usize,
        b_off: usize,
        end_off: usize,
        normal_limit: usize,
    ) -> usize {
        assert!(a_off < b_off && b_off <= end_off && end_off <= src.len());
        let available = end_off - b_off;
        let normal = available.min(normal_limit);
        let src_ptr = src.as_ptr();
        // SAFETY: the contract of `match_len`, asserted above.
        let len = unsafe {
            match_len_fast(
                src_ptr.add(a_off),
                src_ptr.add(b_off),
                src_ptr.add(b_off + normal),
            )
        };
        if !*changed && len == normal && len < available && src[a_off + len] == src[b_off + len] {
            *changed = true;
        }
        len
    }

    /// A search asked next to the reference, and what happened to its slots.
    struct Checked<'a> {
        src: &'a [u8],
        search: OptSearch,
        /// Searches that left their slot alone, grew its range, or replaced it.
        kept: usize,
        grown: usize,
        replaced: usize,
        /// Bytes compared to grow and to replace ranges.
        explored: usize,
    }

    impl<'a> Checked<'a> {
        fn new(src: &'a [u8]) -> Self {
            Self {
                src,
                search: OptSearch::new(0, 0),
                kept: 0,
                grown: 0,
                replaced: 0,
                explored: 0,
            }
        }

        /// Length and `changed` flag of one search, from a cleared flag: both must equal the
        /// reference's.
        fn ask(&mut self, distance: usize, pos: usize, end: usize, limit: usize) {
            let slot = OptSearch::slot(distance, limit);
            let range = |s: &OptSearch| s.ranges.get(slot).copied().unwrap_or_default();
            let old = range(&self.search);
            let mut changed = false;
            let want = reference(&mut changed, self.src, pos - distance, pos, end, limit);
            self.search.changed = false;
            // SAFETY: `reference` asserted the contract.
            let got = unsafe {
                self.search
                    .match_len::<false>(self.src, pos - distance, pos, end, limit)
            };
            assert_eq!(
                (got, self.search.changed),
                (want, changed),
                "distance {distance}, {pos}..{end} of {}, limit {limit}",
                self.src.len()
            );
            let new = range(&self.search);
            if (new.distance, new.first) != (old.distance, old.first) {
                self.replaced += 1;
                self.explored += (new.last - new.first) as usize;
            } else if new.last != old.last {
                self.grown += 1;
                self.explored += (new.last - old.last) as usize;
            } else {
                self.kept += 1;
            }
        }
    }

    fn rng(mut x: u64) -> impl FnMut() -> usize {
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize
        }
    }

    /// `len` bytes that repeat at `distance`, and at no shorter one.
    fn repeated(distance: usize, len: usize) -> Vec<u8> {
        let mut next = rng(distance as u64 + 77);
        let unit: Vec<u8> = (0..distance)
            .map(|i| (next() % 255 + usize::from(i == 0)) as u8)
            .collect();
        unit.iter().copied().cycle().take(len).collect()
    }

    #[test]
    fn long_repeats_match_the_reference_at_every_position() {
        for distance in [1, 3, 128] {
            // Two stretches of over 4096 bytes, parted by a changed byte.
            let mut src = repeated(distance, 11_000);
            src[5_200] ^= 0x55;
            src.extend_from_slice(b"no repeat here");
            let n = src.len();
            let mut s = Checked::new(&src);
            // As the DP does: pass after pass, over the block and over windows of it.
            for window in [n, 3_000, 700] {
                for pos in distance..n {
                    let end = n.min((pos / window + 1) * window);
                    // A repeat match, the look-ahead, and a run (up to the end).
                    for limit in [1022, 510, end - pos] {
                        s.ask(distance, pos, end, limit);
                    }
                }
            }
            assert!(
                s.kept > 2 * n && s.grown > 0 && s.replaced > 0,
                "distance {distance}"
            );
        }
    }

    #[test]
    fn a_long_repeat_is_explored_once() {
        let src = vec![0u8; 1 << 16];
        let mut s = Checked::new(&src);
        for pos in 1..src.len() {
            s.ask(1, pos, src.len(), 1022);
        }
        // Not 1022 bytes at each position.
        assert_eq!(s.explored, src.len() - 1);
        assert!(s.grown + s.replaced <= src.len() / AHEAD + 1);
    }

    #[test]
    fn limits_in_any_order_match_the_reference() {
        let mut src = repeated(3, 9_000);
        src[6_000] ^= 1;
        let n = src.len();
        let all = usize::MAX;
        let limits = [
            0, 1, 6, 7, 8, 9, 254, 509, 510, 511, 512, 1021, 1022, 1023, 1024, 1025, 2048, 5_000,
            all,
        ];
        let mut shared = Checked::new(&src);
        for pos in [
            3, 4, 700, 3_970, 4_975, 4_976, 4_977, 4_978, 5_489, 5_991, 5_992, 5_999, 6_000, 6_003,
        ]
        .into_iter()
        .chain(n - 1_030..n)
        {
            let mut fresh = Checked::new(&src);
            for s in [&mut shared, &mut fresh] {
                for &limit in limits.iter().chain(limits.iter().rev()) {
                    s.ask(3, pos, n, limit);
                    s.ask(3, pos, n.min(pos + 900), limit);
                }
            }
        }
    }

    #[test]
    fn a_window_end_is_not_the_end_of_a_repeat() {
        let src = vec![7u8; 4_000];
        for pos in [1, 500] {
            for limit in [510, 1022] {
                let ends = [0, 1, 7, 8, 9, 600, 1_100, 3_400].map(|len| pos + len);
                let mut s = Checked::new(&src);
                for &end in ends.iter().chain(ends.iter().rev()) {
                    s.ask(1, pos, end, limit);
                }
            }
        }
    }

    #[test]
    fn distances_that_share_a_slot_do_not_mix() {
        let near = 5;
        let far = (near + 1..)
            .find(|&d| OptSearch::slot(d, 0) == OptSearch::slot(near, 0))
            .unwrap();
        // Stretches of one byte repeat at every distance: `near` and `far` stop apart.
        let mut src = vec![0u8; 6_000];
        for at in [1_700, 1_712, 2_900, 5_500] {
            src[at] = 1;
        }
        let mut s = Checked::new(&src);
        for pos in far..src.len() {
            for distance in [near, far, near] {
                s.ask(distance, pos, src.len(), 1022);
            }
        }
        assert!(
            s.replaced > src.len(),
            "{far}: {} ranges replaced",
            s.replaced
        );
    }

    #[test]
    fn searches_in_any_order_match_the_reference() {
        // Stretches of many lengths at a few distances, with stray bytes between them.
        let mut next = rng(0x5eed);
        let mut src: Vec<u8> = (0..300).map(|_| next() as u8).collect();
        let distances = [1, 2, 3, 4, 8, 60, 128, 299];
        while src.len() < 60_000 {
            let distance = distances[next() % distances.len()];
            for _ in 0..next() % [12, 90, 700, 5_000][next() % 4] {
                src.push(src[src.len() - distance]);
            }
            src.push(next() as u8);
        }
        let n = src.len();
        let mut s = Checked::new(&src);
        let mut pos = 300;
        for _ in 0..400_000 {
            // Mostly on through the source, at times far off, back too.
            pos = match next() % 64 {
                0 => 300 + next() % (n - 300),
                1 => 300.max(pos.saturating_sub(next() % 2_000)),
                _ => pos + next() % 3,
            };
            if pos > n {
                pos = 300;
            }
            let end = if next().is_multiple_of(4) {
                pos + next() % (n - pos + 1)
            } else {
                n
            };
            let limit = [1022, 1022, 510, 510, end - pos, next() % 1_500][next() % 6];
            s.ask(distances[next() % distances.len()], pos, end, limit);
        }
        assert!(
            s.kept > 50_000 && s.grown > 500 && s.replaced > 5_000,
            "{} {} {}",
            s.kept,
            s.grown,
            s.replaced
        );
    }

    #[test]
    fn every_search_of_a_tiny_source_matches_the_reference() {
        for text in [
            &b"aaaaaaaaaaaaaaaaaaaaaa"[..],
            b"abababababababXbababab",
            b"abcabcabcabcabcabcabda",
        ] {
            for n in 2..=text.len() {
                let mut s = Checked::new(&text[..n]);
                for pos in 1..=n {
                    for distance in 1..=pos {
                        for end in pos..=n {
                            for limit in 0..=n {
                                s.ask(distance, pos, end, limit);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_normal_search_has_no_table_before_a_long_repeat() {
        assert_eq!(SLOTS * core::mem::size_of::<MatchRange>(), 8 << 10);
        let src = b"abcdefgabcdefgXabcdefgabcdefgab";
        let mut s = Checked::new(src);
        for end in 7..=15 {
            s.ask(7, 7, end, 1022);
        }
        assert_eq!(s.search.ranges.capacity(), 0);
        s.ask(7, 22, src.len(), 1022);
        assert_eq!(s.search.ranges.len(), SLOTS);
        // A raised flag stays up.
        s.search.changed = true;
        // SAFETY: `0 < 7 <= src.len()`.
        assert_eq!(
            unsafe { s.search.match_len::<false>(src, 0, 7, src.len(), 1022) },
            7
        );
        assert!(s.search.changed);
    }

    /// The replay search as it was, with ranges of three `usize`s.
    struct ReplayReference {
        remaining: u64,
        exhausted: bool,
        ranges: Vec<(usize, usize, usize)>,
    }

    impl ReplayReference {
        fn match_len(
            &mut self,
            src: &[u8],
            a_off: usize,
            b_off: usize,
            end_off: usize,
            normal_limit: usize,
        ) -> usize {
            let available = end_off - b_off;
            let normal = available.min(normal_limit);
            let distance = b_off - a_off;
            let idx = (distance.wrapping_mul(2654435761usize) >> 20) & (self.ranges.len() - 1);
            let range = self.ranges[idx];
            if range.0 == distance && range.1 <= b_off && b_off <= range.2 {
                return (range.2 - b_off).min(available);
            }
            let limit = normal + ((available - normal) as u64).min(self.remaining) as usize;
            let len = equal_bytes(src, distance, b_off, b_off + limit);
            if len > normal {
                self.remaining -= (len - normal) as u64;
            }
            if len == limit && len < available && src[a_off + len] == src[b_off + len] {
                self.exhausted = true;
            }
            if !self.exhausted && len > normal {
                self.ranges[idx] = (distance, b_off, b_off + len);
            }
            len
        }
    }

    #[test]
    fn a_replay_spends_its_budget_as_before() {
        let mut src = repeated(12, 20_000);
        for at in [900, 4_000, 4_020, 11_000] {
            src[at] ^= 1;
        }
        let n = src.len();
        let mut next = rng(42);
        for budget in [0, 700, 5_000, 90_000, u64::MAX] {
            let mut want = ReplayReference {
                remaining: budget,
                exhausted: false,
                ranges: vec![(0, 0, 0); 4096],
            };
            let mut got = OptSearch::new(budget, 4096);
            for pos in 48..n {
                let distance = 12 * (1 + next() % 4);
                let limit = [1022, 510, 254][next() % 3];
                let end = n.min((pos / 7_000 + 1) * 7_000);
                let len = want.match_len(&src, pos - distance, pos, end, limit);
                // SAFETY: `distance <= pos <= end <= src.len()`.
                let l = unsafe { got.match_len::<true>(&src, pos - distance, pos, end, limit) };
                assert_eq!(
                    (l, got.remaining, got.exhausted, got.changed),
                    (len, want.remaining, want.exhausted, false),
                    "budget {budget}, distance {distance}, {pos}..{end}, limit {limit}"
                );
                if got.exhausted {
                    break;
                }
            }
            assert_eq!(got.exhausted, budget < 90_000, "budget {budget}");
        }
    }
}
