// Binary Tree (BT4) + 2-way Hash2/Hash3 match finder with two sampled tiers past the
// dense window of a long chunk (up to 128 MiB), whose tree walks `BlockSearch` overlaps,
// plus PriceModel for iterative optimal DP with dynamic top-63 order-1 literal contexts,
// short-rep (ml=1 at rep0), and 4-context lenToPosState offset slots.
// Binary-tree matchfinder (`Bt4`) and `lenToPosState`/`short_rep` model adapted from Igor
// Pavlov's LZMA SDK (Public Domain).
// Ported from C++ src/lz/bt_opt.h.

use core::mem::MaybeUninit;

#[derive(Clone, Copy, Default)]
pub struct Match {
    pub len: u32,
    pub dist: u32,
}

/// Reads a little-endian `u32` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 4 bytes.
#[inline(always)]
unsafe fn load_u32_le(p: *const u8) -> u32 {
    // SAFETY: caller guarantees `p` is valid for 4 bytes; `read_unaligned` has no alignment need.
    u32::from_le(unsafe { core::ptr::read_unaligned(p as *const u32) })
}

/// Reads a little-endian `u64` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 8 bytes.
#[inline(always)]
unsafe fn load_u64_le(p: *const u8) -> u64 {
    // SAFETY: caller guarantees `p` is valid for 8 bytes; `read_unaligned` has no alignment need.
    u64::from_le(unsafe { core::ptr::read_unaligned(p as *const u64) })
}

/// Software prefetch hint; never dereferences `p`, so any address is accepted.
#[inline(always)]
pub(super) fn prefetch_t0(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `_mm_prefetch` is a pure cache hint and never faults, even on invalid addresses.
        unsafe {
            core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}

/// Largest distance a match may have: a distance minus one fits the 27 bits of a match word.
const MAX_DIST: usize = 1 << 27;
/// Dense window of a long level 6 or 7 chunk with sampled tiers.
const HIER_DENSE: u32 = 4 << 20;
/// Levels whose window is at most this (6 and 7) keep one dense tree over their whole window
/// on chunks of any length: on 64 MiB segments it codes smaller and faster than a 4 MiB
/// tree plus sampled tiers (universal-v2 tar, 16 threads:
/// L6 -0.06% / -10%, L7 -0.09% / -4%), for more memory per worker.
const FULL_DENSE_MAX: u32 = 32 << 20;
/// Dense window of a long level 8 or 9 chunk with sampled tiers (`far == true`).
/// The table size grows monotonically above 16 MiB.
const HIER_DENSE_L9: u32 = 16 << 20;
/// Tier 2 covers the distances from the dense window to this far past it; tier 3 the rest.
const MID_SPAN: usize = 12 << 20;
/// Level-9 tier 2 covers 16..32 MiB at step 2 so every >= 7-byte match hits a sampled position.
const MID_SPAN_L9: usize = 16 << 20;
const MID_STEP_L9: usize = 2;
/// Tier 2 inserts every 4th position, with a slot for each one of its span; tier 3 every
/// 16th, with a slot for every other one. On enwik8, the same 12 MiB spent on sampling every
/// 2nd or every position codes larger, and the far tier keeps all but 0.03 % of its gain at
/// half load.
const MID_STEP: usize = 4;
const MID_SLOTS_PCT: usize = 100;
const FAR_STEP: usize = 16;
const FAR_SLOTS_PCT: usize = 50;
const FAR_SLOTS_PCT_L9: usize = 100;
/// Slots per tier bucket, newest first.
const TIER_WAYS: usize = 4;
/// Bytes a tier key spans, and the shortest match the tiers return: a far distance costs
/// about as much as five or six literals.
const TIER_KEY: usize = 6;
/// Bytes a key is read from (one unaligned 8-byte load).
const TIER_READ: usize = 8;
/// Distances found by the tiers that are checked at every position (one 64-byte cache line).
const DIST_CACHE: usize = 16;
/// Tier matches added at one position at most.
const TIER_MAX_OUT: usize = 4;
/// Tier keys are hashed this many positions ahead of their lookup, and their buckets loaded ...
const KEY_AHEAD: usize = 16;
/// ... then, when this close, the sources whose tag agrees.
const SOURCE_AHEAD: usize = 8;
/// Keys kept from their hash to their lookup: those of the lookahead, and `KEY_AHEAD` more.
const KEY_RING: usize = 32;
const _: () = assert!(FAR_STEP - 1 + KEY_AHEAD < KEY_RING && MID_STEP <= FAR_STEP && MID_STEP_L9 <= FAR_STEP);
/// Samples between an insertion and the one whose bucket it loads.
const INSERT_AHEAD: usize = 8;
/// Positions an equality mask of the distance cache covers.
const EQUAL_SPAN: usize = 32;

/// Length of the common prefix of `a` and `b`.
#[inline]
pub(super) fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut i = 0;
    while i + 8 <= n {
        let x = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let y = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if x != y {
            return i + ((x ^ y).trailing_zeros() / 8) as usize;
        }
        i += 8;
    }
    i + a[i..].iter().zip(&b[i..]).take_while(|(x, y)| x == y).count()
}

/// One sampled tier: the positions that are a multiple of `step` enter it once the coder is
/// `delay` bytes past them, so its slots only hold distances the dense tree cannot reach.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct TierGeom {
    /// Number of buckets (zero: the tier is off).
    buckets: usize,
    step: usize,
    delay: usize,
}

impl TierGeom {
    /// A match is looked up at most `step - 1` bytes ahead of its start, at its first
    /// sampled position.
    const fn lookahead(self) -> usize {
        self.step - 1
    }
}

/// Every size the finder takes from a chunk: the one rule behind `init` and `table_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    win: u32,
    h4_bits: u32,
    /// Tree positions: the whole window, or the chunk when it is shorter.
    tree: usize,
    /// Largest distance the tiers return (zero without tiers).
    reach: usize,
    tiers: [TierGeom; 2],
}

impl Geometry {
    fn words(&self) -> usize {
        (1usize << BTMatchFinder::H2_BITS)
            + (4usize << BTMatchFinder::H3_BITS)
            + (1usize << self.h4_bits)
            + self.tree * 2
            + self.tiers.iter().map(|t| t.buckets * TIER_WAYS).sum::<usize>()
    }
}

#[derive(Default)]
struct Tier {
    geom: TierGeom,
    tab: Vec<u32>,
    /// Next sampled position to insert (zero: the tier is still empty).
    next_insert: usize,
    /// Next position whose key is looked up.
    next_lookup: usize,
    /// Next position whose key is hashed.
    next_key: usize,
    /// First slot of the bucket, and tag in place, of the last keys hashed, by position modulo
    /// `KEY_RING`.
    keys: [(u32, u32); KEY_RING],
}

impl Tier {
    /// The bucket of the key hashed for `q`, and its slots with the tag of the key, one bit each.
    #[inline(always)]
    fn probe(&self, q: usize, tag_mask: u32) -> ([u32; TIER_WAYS], u32) {
        let (bucket, tag) = self.keys[q % KEY_RING];
        let slots: [u32; TIER_WAYS] = self.tab[bucket as usize..][..TIER_WAYS].try_into().unwrap();
        let mut agree = 0;
        for (way, &slot) in slots.iter().enumerate() {
            agree |= u32::from((slot != 0) & (slot & tag_mask == tag)) << way;
        }
        (slots, agree)
    }
}

pub struct BTMatchFinder {
    h4_bits: u32,
    win_size: u32,
    win_mask: usize,
    max_depth: u32,
    last_pos: Option<usize>,

    h2: Vec<u32>,
    h3: Vec<u32>,
    h4: Vec<u32>,
    /// Two slots per tree position. Uninitialized by design: each position's two slots
    /// are written upon insertion, and only strictly earlier inserted positions within
    /// `win_size - 1` are followed. A chunk shorter than the window never wraps, so the
    /// table then holds the positions of the chunk and no more.
    son: Vec<MaybeUninit<u32>>,

    /// Tier 2 (mid range, dense sampling) and tier 3 (far range, sparse sampling).
    tiers: [Tier; 2],
    reach: usize,
    /// A tier slot holds `position + 1` in its low `pos_bits` bits and a tag above them.
    pos_bits: u32,
    /// Most recent tier distances, newest first (zero: empty).
    dist_cache: [u32; DIST_CACHE],
    /// Bit `i` of an entry: the byte at `equal_base + i` equals the one that distance before it.
    /// Unknown bits are set.
    dist_equal: [u32; DIST_CACHE],
    equal_base: usize,

    /// Tree nodes the last call of `find_matches` visited (or more, past a match of `THROTTLE`
    /// bytes).
    visited: u32,
    /// The walks of `BlockSearch` do not overlap at present, as they would lose time. A chunk
    /// starts like this.
    paused: bool,
    /// Buffers of `BlockSearch`, kept from one block to the next.
    walk_found: Vec<Match>,
    walk_log: Vec<Opened>,
}

impl Default for BTMatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

impl BTMatchFinder {
    const H2_BITS: u32 = 16;
    const H3_BITS: u32 = 17;

    pub fn new() -> Self {
        Self {
            h4_bits: 22,
            win_size: 1u32 << 24,
            win_mask: (1usize << 24) - 1,
            max_depth: 64,
            last_pos: None,
            h2: Vec::new(),
            h3: Vec::new(),
            h4: Vec::new(),
            son: Vec::new(),
            tiers: Default::default(),
            reach: 0,
            pos_bits: 32,
            dist_cache: [0; DIST_CACHE],
            dist_equal: [0; DIST_CACHE],
            equal_base: 0,
            visited: 0,
            paused: true,
            walk_found: Vec::new(),
            walk_log: Vec::new(),
        }
    }

    /// Window, H4 width and tree positions of a dense window of at most `max_win` bytes.
    fn dense(chunk_len: usize, max_win: u32) -> (u32, u32, usize) {
        let mut w: u32 = 1u32 << 18;
        while w < max_win && (w as usize) < chunk_len {
            w <<= 1;
        }
        if w > max_win {
            w = max_win;
        }
        // Table of a window in full use.
        let full = if w >= (1u32 << 25) {
            23
        } else if w >= (1u32 << 23) {
            22
        } else {
            20
        };
        // A chunk shorter than its window fills fewer buckets. The smallest table that
        // keeps it under five positions per bucket codes the same bytes (within 10 on 4 to
        // 18 MiB chunks) for up to a tenth more search time, and a quarter of the memory.
        let h4_bits = if chunk_len < w as usize {
            (20..full).find(|&b| chunk_len <= 5usize << b).unwrap_or(full)
        } else {
            full
        };
        // Without wrapping, the tree needs the positions of the chunk and no more.
        let tree = chunk_len.clamp(1, w as usize);
        (w, h4_bits, tree)
    }

    /// Sizes for a chunk. For levels 6 and 7 (`!far`), up to twice the 4 MiB dense window keeps
    /// a single dense tree and longer chunks switch to a 4 MiB dense tree + sampled tiers
    /// (`geometry_with` and `full_dense`: levels 6 and 7 keep one tree over their window).
    /// For levels 8 and 9 (`far`), chunks up to 16 MiB keep a dense tree of `chunk_len` and longer
    /// chunks monotonically keep a 16 MiB dense tree + step-2 mid tier (16..32 MiB) + far tier
    /// (32..128 MiB), unless level 9 has a budget for one dense tree.
    #[cfg(test)]
    fn geometry(chunk_len: usize, max_win: u32, far: bool) -> Geometry {
        Self::geometry_with(chunk_len, max_win, far, false)
    }

    /// `geometry`, or with `full_dense` one dense tree over the window of levels 6, 7 and 9.
    fn geometry_with(chunk_len: usize, max_win: u32, far: bool, full_dense: bool) -> Geometry {
        let dense_cap = if full_dense && far && max_win == MAX_DIST as u32 {
            // Level 9 can spend the plan on an exact tree up to the format's reach.
            max_win
        } else if far {
            HIER_DENSE_L9.min(max_win)
        } else if full_dense && max_win <= FULL_DENSE_MAX {
            max_win
        } else {
            HIER_DENSE.min(max_win)
        };
        let dense_limit = if far { dense_cap as usize } else { 2 * dense_cap as usize };
        if max_win <= dense_cap || chunk_len <= dense_limit {
            let (win, h4_bits, tree) = Self::dense(chunk_len, max_win);
            return Geometry { win, h4_bits, tree, reach: 0, tiers: [TierGeom::default(); 2] };
        }
        let (win, h4_bits, tree) = Self::dense(chunk_len, dense_cap);
        let level_reach = if far { MAX_DIST } else { max_win as usize };
        let reach = level_reach.min(chunk_len - 1);
        let w = win as usize;
        // Distances `lo..=hi` of a tier: `slots` slots per 100 sampled positions.
        let tier = |lo: usize, hi: usize, step: usize, slots: usize| {
            let positions = (hi + 1 - lo).div_ceil(step);
            let lookahead = step - 1;
            debug_assert!(lo >= TIER_READ + lookahead);
            TierGeom {
                buckets: (positions * slots).div_ceil(100 * TIER_WAYS).max(1),
                step,
                // Looked up `lookahead` bytes early, a position must already be there.
                delay: lo - lookahead,
            }
        };
        let (mid_span, mid_step) = if far { (MID_SPAN_L9, MID_STEP_L9) } else { (MID_SPAN, MID_STEP) };
        let mid_hi = reach.min(w - 1 + mid_span);
        let mid = tier(w, mid_hi, mid_step, MID_SLOTS_PCT);
        let far_slots_pct = if far { FAR_SLOTS_PCT_L9 } else { FAR_SLOTS_PCT };
        let far = if reach > mid_hi {
            tier(mid_hi + 1, reach, FAR_STEP, far_slots_pct)
        } else {
            TierGeom::default()
        };
        Geometry { win, h4_bits, tree, reach, tiers: [mid, far] }
    }

    /// Bytes `init` allocates for the same arguments.
    pub fn table_bytes(chunk_len: usize, max_win: u32, enable_ldm: bool) -> usize {
        Self::table_bytes_with(chunk_len, max_win, enable_ldm, false)
    }

    /// Bytes `init_with` allocates for the same arguments.
    pub fn table_bytes_with(chunk_len: usize, max_win: u32, enable_ldm: bool, full_dense: bool) -> usize {
        Self::geometry_with(chunk_len, max_win, enable_ldm, full_dense).words() * 4
    }

    /// Sizes and clears the tables for one chunk. Positions given to `find_matches` and
    /// `skip_pos` afterwards must lie below `chunk_len`. `enable_ldm` extends the reach of
    /// a long chunk from `max_win` to 128 MiB.
    pub fn init(&mut self, chunk_len: usize, max_win: u32, depth: u32, enable_ldm: bool) {
        self.init_with(chunk_len, max_win, depth, enable_ldm, false);
    }

    /// `init`, or with `full_dense` one dense tree over the window of levels 6, 7 and 9
    /// (more memory, smaller and faster on long chunks).
    pub fn init_with(&mut self, chunk_len: usize, max_win: u32, depth: u32, enable_ldm: bool, full_dense: bool) {
        self.set_geometry(Self::geometry_with(chunk_len, max_win, enable_ldm, full_dense), chunk_len, depth);
    }

    /// Sizes and clears the tables of the geometry `g`.
    fn set_geometry(&mut self, g: Geometry, chunk_len: usize, depth: u32) {
        let (w, h4_bits, tree) = (g.win, g.h4_bits, g.tree);
        self.win_size = w;
        self.win_mask = (w - 1) as usize;
        self.max_depth = depth;
        self.last_pos = None;
        self.paused = true;
        self.h4_bits = h4_bits;
        self.reach = g.reach;
        // `position + 1 <= chunk_len` fits `pos_bits`; the rest of the slot is tag.
        self.pos_bits = (usize::BITS - chunk_len.leading_zeros()).min(32);
        self.dist_cache = [0; DIST_CACHE];
        self.dist_equal = [0; DIST_CACHE];
        self.equal_base = 0;
        for (t, geom) in self.tiers.iter_mut().zip(g.tiers) {
            t.geom = geom;
            t.next_insert = 0;
            t.next_lookup = 0;
            t.next_key = 0;
            let len = geom.buckets * TIER_WAYS;
            if t.tab.capacity() < len {
                t.tab = Vec::new();
                t.tab.reserve_exact(len);
            }
            t.tab.clear();
            t.tab.resize(len, 0);
        }

        let h2_len = 1usize << Self::H2_BITS;
        self.h2.resize(h2_len, 0);
        self.h2.fill(0);
        let h3_len = 4usize << Self::H3_BITS;
        self.h3.resize(h3_len, 0);
        self.h3.fill(0);
        let h4_len = 1usize << self.h4_bits;
        self.h4.resize(h4_len, 0);
        self.h4.fill(0);
        let son_len = tree * 2;
        if self.son.capacity() < son_len {
            self.son.clear();
            self.son.reserve_exact(son_len);
        }
        // SAFETY: MaybeUninit<u32> requires no initialization; BT4 only reads slots
        // previously written when inserting positions strictly within `win_size - 1`.
        unsafe {
            self.son.set_len(son_len);
        }
    }

    /// Checks the table geometry that the unchecked indexing in `find_matches`/`skip_pos`
    /// relies on (tables sized by `init`, and pub fields not desynchronized afterwards).
    /// A handful of well-predicted compares per position; negligible next to a BT4 walk.
    ///
    /// The tree holds either a whole window, or the positions of a chunk shorter than the
    /// window: `pos` and every earlier position then index it without wrapping.
    #[inline(always)]
    fn assert_tables(&self, pos: usize) {
        assert!(
            self.h2.len() == 1usize << Self::H2_BITS
                && self.h3.len() == 4usize << Self::H3_BITS
                && (1..=32).contains(&self.h4_bits)
                && self.h4.len() == 1usize << self.h4_bits
                && (self.win_mask < self.son.len() / 2 || pos < self.son.len() / 2)
                && self.reach <= MAX_DIST
                && self.tiers.iter().all(|t| t.tab.len() == t.geom.buckets * TIER_WAYS),
            "BTMatchFinder used before init() or with inconsistent table sizes"
        );
    }

    /// 16-bit hash of the 2 bytes at `p` (always `< h2.len()`).
    ///
    /// # Safety
    /// `p` must be valid for reads of 2 bytes.
    #[inline(always)]
    unsafe fn calc_h2(p: *const u8) -> usize {
        // SAFETY: caller guarantees `p` is valid for 2 bytes.
        unsafe { (*p as usize) | ((*p.add(1) as usize) << 8) }
    }

    /// `H3_BITS`-bit hash of the 3 bytes at `p` (always `< h3.len() / 4`).
    ///
    /// # Safety
    /// `p` must be valid for reads of 3 bytes.
    #[inline(always)]
    unsafe fn calc_h3(p: *const u8) -> usize {
        // SAFETY: caller guarantees `p` is valid for 3 bytes.
        let v = unsafe { (*p as u32) | ((*p.add(1) as u32) << 8) | ((*p.add(2) as u32) << 16) };
        (v.wrapping_mul(2654435761u32) >> (32 - Self::H3_BITS)) as usize
    }

    /// `h4_bits`-bit hash of the 4 bytes at `p` (always `< h4.len()` once `assert_tables` held).
    ///
    /// # Safety
    /// `p` must be valid for reads of 4 bytes.
    #[inline(always)]
    unsafe fn calc_h4(&self, p: *const u8) -> usize {
        // SAFETY: caller guarantees `p` is valid for 4 bytes.
        let v = unsafe { load_u32_le(p) };
        (v.wrapping_mul(2654435761u32) >> (32 - self.h4_bits)) as usize
    }

    /// First slot of the bucket and tag of the `TIER_KEY`-byte key at `q`. The tag comes
    /// from a second hash of the key, so a slot whose tag agrees seldom holds another key,
    /// and the cache seldom checks a distance for nothing. (A tag drawn from the next 8 bytes
    /// instead, which keeps matches of 16 bytes or more, coded enwik8 0.14 % larger.)
    /// Panics unless `q + TIER_READ <= src.len()`.
    #[inline(always)]
    fn tier_key(src: &[u8], q: usize, buckets: usize) -> (usize, u32) {
        let key = Self::key_bytes(src, q);
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // Multiply-shift maps the high half of the hash onto any bucket count (< 2^32).
        let bucket = (((h >> 32) * buckets as u64) >> 32) as usize;
        let tag = ((key >> 29) ^ key).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 32;
        (bucket * TIER_WAYS, tag as u32)
    }

    /// The `TIER_KEY` bytes at `q`. Panics unless `q + TIER_READ <= src.len()`.
    #[inline(always)]
    fn key_bytes(src: &[u8], q: usize) -> u64 {
        let bytes: [u8; TIER_READ] = src[q..q + TIER_READ].try_into().unwrap();
        u64::from_le_bytes(bytes) & (u64::MAX >> (64 - 8 * TIER_KEY))
    }

    /// Tag bits a slot keeps above its position.
    #[inline(always)]
    fn tag_mask(&self) -> u32 {
        u32::MAX.checked_shl(self.pos_bits).unwrap_or(0)
    }

    /// Inserts the sampled positions that the coder, now at `pos`, left far enough behind.
    /// Every tier position `p` lies at least `delay >= TIER_READ` bytes below `pos`, so its
    /// key is in `src`, and each one is inserted once, skipped positions included.
    fn tier_insert(&mut self, src: &[u8], pos: usize) {
        let tag_mask = self.tag_mask();
        let pos_bits = self.pos_bits;
        for t in &mut self.tiers {
            let g = t.geom;
            if g.buckets == 0 || pos < g.delay {
                continue;
            }
            let last = pos - g.delay;
            while t.next_insert <= last {
                let p = t.next_insert;
                // The bucket of a later sample is on its way.
                let later = p + INSERT_AHEAD * g.step;
                if later + TIER_READ <= src.len() {
                    let (b, _) = Self::tier_key(src, later, g.buckets);
                    prefetch_t0(t.tab.as_ptr().wrapping_add(b).cast());
                }
                let (b, tag) = Self::tier_key(src, p, g.buckets);
                let slots = &mut t.tab[b..b + TIER_WAYS];
                slots.copy_within(0..TIER_WAYS - 1, 1);
                slots[0] = (p as u32 + 1) | (tag.checked_shl(pos_bits).unwrap_or(0) & tag_mask);
                t.next_insert += g.step;
            }
        }
    }

    /// Looks up the tier keys of every position from `pos` to its lookahead not yet looked
    /// up, and keeps the distances whose tag agrees in the cache. Keys end at `key_end`.
    fn tier_lookup(&mut self, src: &[u8], pos: usize, key_end: usize) {
        let tag_mask = self.tag_mask();
        let pos_mask = !tag_mask;
        let pos_bits = self.pos_bits;
        let floor = (self.win_size - 1) as usize;
        let reach = self.reach;
        // Far tier first: the mid tier's nearer distances end up in front of the cache.
        for t in self.tiers.iter_mut().rev() {
            if t.geom.buckets == 0 {
                continue;
            }
            let first = t.next_lookup.max(pos);
            let last = (pos + t.geom.lookahead()).min(key_end);
            t.next_lookup = first.max(last + 1);
            if t.next_insert == 0 {
                // The tier is still empty: nothing to find, and no bucket to load.
                continue;
            }
            let ahead = (last + KEY_AHEAD).min(key_end);
            t.next_key = t.next_key.max(first);
            while t.next_key <= ahead {
                let (b, tag) = Self::tier_key(src, t.next_key, t.geom.buckets);
                prefetch_t0(t.tab.as_ptr().wrapping_add(b).cast());
                t.keys[t.next_key % KEY_RING] = (b as u32, tag.checked_shl(pos_bits).unwrap_or(0) & tag_mask);
                t.next_key += 1;
            }
            for q in first..=last {
                if q + SOURCE_AHEAD <= ahead {
                    let (slots, mut agree) = t.probe(q + SOURCE_AHEAD, tag_mask);
                    while agree != 0 {
                        let p1 = slots[agree.trailing_zeros() as usize] & pos_mask;
                        prefetch_t0(src.as_ptr().wrapping_add(p1 as usize - 1));
                        agree &= agree - 1;
                    }
                }
                let (slots, mut agree) = t.probe(q, tag_mask);
                // Oldest slot first, so the newest (nearest) distance ends up in front.
                while agree != 0 {
                    let way = 31 - agree.leading_zeros();
                    agree ^= 1 << way;
                    // Inserted positions lie below `pos`, so `cand < q`.
                    let cand = (slots[way as usize] & pos_mask) as usize - 1;
                    let d = q - cand;
                    if d > floor && d <= reach && Self::key_bytes(src, cand) == Self::key_bytes(src, q) {
                        let equal =
                            if d <= self.equal_base { Self::equal_mask(src, self.equal_base, d) } else { u32::MAX };
                        // To the front, over the oldest entry if new.
                        let at = self.dist_cache.iter().position(|&c| c == d as u32).unwrap_or(DIST_CACHE - 1);
                        self.dist_cache.copy_within(0..at, 1);
                        self.dist_cache[0] = d as u32;
                        self.dist_equal.copy_within(0..at, 1);
                        self.dist_equal[0] = equal;
                    }
                }
            }
        }
    }

    /// Cache entries that may hold a match at `pos`, one bit each: all of them but those known
    /// to differ in the `TIER_KEY` bytes from `pos` on.
    #[inline(always)]
    fn cache_candidates(&self, pos: usize) -> u32 {
        const KEY: u32 = (1 << TIER_KEY) - 1;
        let at = (pos - self.equal_base) as u32;
        let mut candidates = 0;
        for (i, &equal) in self.dist_equal.iter().enumerate() {
            candidates |= u32::from((equal >> at) & KEY == KEY) << i;
        }
        candidates
    }

    /// Adds the tier matches at `pos` to `out`: the cached distances past `max_dist`, checked
    /// byte by byte and kept when longer than `best_len` (at most `TIER_MAX_OUT` of them).
    #[allow(clippy::too_many_arguments)]
    fn tier_matches(
        &mut self,
        src: &[u8],
        pos: usize,
        chunk_limit: usize,
        blk_avail: usize,
        max_dist: usize,
        mut best_len: u32,
        out: &mut [Match],
        mut nmatch: usize,
    ) -> usize {
        #[cfg(test)]
        if probe::mode() == probe::Mode::Sequential {
            return self.plain_tier_matches(src, pos, chunk_limit, blk_avail, max_dist, best_len, out, nmatch);
        }
        self.tier_insert(src, pos);
        let Some(key_end) = chunk_limit.checked_sub(TIER_READ) else { return nmatch };
        // The masks speak for the `TIER_KEY` bytes from `pos` on, or start over from there.
        // Near the end of `src`, where they cannot, every distance is checked.
        let known = pos + EQUAL_SPAN <= src.len();
        if known && pos - self.equal_base > EQUAL_SPAN - TIER_KEY {
            self.equal_base = pos;
            for (equal, &d) in self.dist_equal.iter_mut().zip(&self.dist_cache) {
                let d = d as usize;
                *equal = match d {
                    0 => 0,
                    _ if d <= pos => Self::equal_mask(src, pos, d),
                    _ => u32::MAX,
                };
            }
        }
        self.tier_lookup(src, pos, key_end);
        if blk_avail < TIER_KEY {
            return nmatch;
        }
        let mut candidates = if known { self.cache_candidates(pos) } else { u32::MAX >> (32 - DIST_CACHE) };
        let cur = &src[pos..pos + blk_avail];
        let mut added = 0;
        while candidates != 0 && added < TIER_MAX_OUT {
            let d = self.dist_cache[candidates.trailing_zeros() as usize] as usize;
            candidates &= candidates - 1;
            if d == 0 || d <= max_dist || d > pos {
                continue;
            }
            let len = common_prefix(&src[pos - d..pos - d + blk_avail], cur);
            if len >= TIER_KEY && len as u32 > best_len {
                while nmatch > 0 && out[nmatch - 1].dist as usize >= d {
                    nmatch -= 1;
                }
                out[nmatch] = Match { len: len as u32, dist: d as u32 };
                nmatch += 1;
                best_len = len as u32;
                added += 1;
            }
        }
        nmatch
    }

    /// Bit `i`: the byte at `at + i` equals the one `d` before it.
    #[inline(always)]
    fn equal_mask(src: &[u8], at: usize, d: usize) -> u32 {
        let a: &[u8; EQUAL_SPAN] = src[at..at + EQUAL_SPAN].try_into().unwrap();
        let b: &[u8; EQUAL_SPAN] = src[at - d..at - d + EQUAL_SPAN].try_into().unwrap();
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: AVX2 is enabled, and each array holds the 32 bytes loaded from it.
        unsafe {
            use core::arch::x86_64::{_mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};
            let (a, b) = (_mm256_loadu_si256(a.as_ptr().cast()), _mm256_loadu_si256(b.as_ptr().cast()));
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            (0..EQUAL_SPAN).fold(0, |mask, i| mask | u32::from(a[i] == b[i]) << i)
        }
    }

    /// Starts the loads the next positions need first: the H3 and H4 slots of `pos + 2`, and
    /// the tree root of `pos + 1`, whose own slot the call at `pos - 1` started.
    ///
    /// # Safety
    /// `src_ptr` must be readable up to `pos + 6`.
    #[inline(always)]
    unsafe fn prefetch_next(&self, src_ptr: *const u8, pos: usize, son_p: *const u32) {
        // SAFETY: all hashes read below `pos + 6`, `calc_h4` is below the `h4` size, and
        // `calc_h3 << 2` is below the `h3` size.
        unsafe {
            let after = self.calc_h4(src_ptr.add(pos + 2));
            prefetch_t0(self.h4.as_ptr().add(after).cast());
            let after3 = Self::calc_h3(src_ptr.add(pos + 2)) << 2;
            prefetch_t0(self.h3.as_ptr().add(after3).cast());
            let root = *self.h4.get_unchecked(self.calc_h4(src_ptr.add(pos + 1)));
            if root > 0 {
                let cand = (root - 1) as usize;
                prefetch_t0(son_p.wrapping_add((cand & self.win_mask) << 1).cast());
                prefetch_t0(src_ptr.wrapping_add(cand));
            }
        }
    }

    /// Finds matches at `pos` and inserts it into the BT4/H2/H3 structures (and, in a long
    /// chunk, the sampled tiers).
    ///
    /// Requires `pos <= blk_limit <= chunk_limit <= src.len()`, `out.len() >= max_depth + 6`,
    /// and a prior `init()` (all asserted). Positions must be inserted with the same `src`
    /// since the last `init()`; the tables then only reference already-inserted positions.
    pub fn find_matches(
        &mut self,
        src: &[u8],
        pos: usize,
        chunk_limit: usize,
        blk_limit: usize,
        nice_len: u32,
        out: &mut [Match],
    ) -> usize {
        assert!(pos <= blk_limit && blk_limit <= chunk_limit && chunk_limit <= src.len());
        assert!(out.len() >= self.max_depth as usize + 6);
        assert!(
            self.last_pos.is_none_or(|p| pos > p),
            "BTMatchFinder positions must be strictly increasing"
        );
        self.assert_tables(pos);
        // SAFETY: just checked.
        unsafe { self.find_matches_at(src, pos, chunk_limit, blk_limit, nice_len, out) }
    }

    /// `find_matches` without its checks.
    ///
    /// # Safety
    /// What `find_matches` checks holds.
    #[inline(always)]
    unsafe fn find_matches_at(
        &mut self,
        src: &[u8],
        pos: usize,
        chunk_limit: usize,
        blk_limit: usize,
        nice_len: u32,
        out: &mut [Match],
    ) -> usize {
        self.last_pos = Some(pos);
        let mut nmatch: usize = 0;
        let blk_avail = blk_limit - pos;
        let chunk_avail = chunk_limit - pos;
        let src_ptr = src.as_ptr();

        if blk_avail < 2 || chunk_avail < 4 {
            // SAFETY: `pos + blk_avail <= src.len()`, so the 2/3-byte hash reads are in bounds;
            // `calc_h2 < 2^16 == h2.len()` and `(calc_h3 << 2) + 3 < 4 << H3_BITS == h3.len()`
            // (asserted by `assert_tables`).
            unsafe {
                if blk_avail >= 2 {
                    *self.h2.get_unchecked_mut(Self::calc_h2(src_ptr.add(pos))) = (pos + 1) as u32;
                }
                if blk_avail >= 3 {
                    let hv3 = Self::calc_h3(src_ptr.add(pos)) << 2;
                    let h3p = self.h3.as_mut_ptr().add(hv3);
                    *h3p.add(3) = *h3p.add(2);
                    *h3p.add(2) = *h3p.add(1);
                    *h3p.add(1) = *h3p;
                    *h3p = (pos + 1) as u32;
                }
            }
            return 0;
        }

        let bt_max_len = chunk_avail.min(nice_len as usize);
        let max_dist = pos.min((self.win_size - 1) as usize) as u32;
        let win_mask = self.win_mask;

        let mut best_len: u32 = 1;

        // SAFETY: (whole block)
        // - Reads from `cur_p` stay below `bt_max_len <= chunk_avail` (BT4, 8-byte loads only when
        //   `len + 8 <= bt_max_len`) or below `blk_avail <= chunk_avail` (H3), and
        //   `pos + chunk_avail == chunk_limit <= src.len()` (asserted); `chunk_avail >= 5` guards
        //   the `cur_p + 1` hash.
        // - Candidates are earlier inserted positions: H3/BT4 reads only happen after
        //   `pos - cand <= max_dist` (a stale `cand > pos` wraps and fails),
        //   so `cand <= pos` and `cand + len < pos + blk_avail/bt_max_len` stays in `src`.
        // - Hash indices are bounded by their bit widths and `assert_tables`; `son` indices are
        //   `((x & win_mask) << 1) + {0,1} < son.len()` for every `x <= pos` (`assert_tables`:
        //   a whole window, or no wrap up to `pos`). Every `son` slot followed belongs to an
        //   inserted position, and insertion always writes both of that position's slots.
        // - `out` holds at most 2 (H2/H3) + max_depth (BT4) matches here; the tiers add
        //   `TIER_MAX_OUT` (4) at most, so `max_depth + 6` (asserted above) holds them all.
        unsafe {
            let cur_p = src_ptr.add(pos);
            let out_p = out.as_mut_ptr();
            let son_p = self.son.as_mut_ptr() as *mut u32;

            // Hoist H4 lookup & issue software prefetches before H2/H3 work so the BT4 root
            // node and next position's H4 bucket arrive in L1/L2 in parallel.
            let hv4 = self.calc_h4(cur_p);
            let mut cur = *self.h4.get_unchecked(hv4);
            *self.h4.get_unchecked_mut(hv4) = (pos + 1) as u32;
            if chunk_avail >= 6 {
                self.prefetch_next(src_ptr, pos, son_p);
            }
            if cur > 0 {
                let first_cand = (cur - 1) as usize;
                if pos - first_cand <= max_dist as usize {
                    prefetch_t0(son_p.add((first_cand & win_mask) << 1) as *const u8);
                    prefetch_t0(src_ptr.add(first_cand));
                }
            }

            // 1. Check hash2 (very close 2-byte matches, dist <= 1024).
            let hv2 = Self::calc_h2(cur_p);
            let p2 = *self.h2.get_unchecked(hv2);
            *self.h2.get_unchecked_mut(hv2) = (pos + 1) as u32;
            if p2 > 0 {
                let d = (pos - (p2 as usize - 1)) as u32;
                if d > 0 && d <= 1024 && d <= max_dist {
                    *out_p.add(nmatch) = Match { len: 2, dist: d };
                    nmatch += 1;
                    best_len = 2;
                }
            }

            // 2. Check 4-way hash3 (close 3-byte matches only, dist <= 65536).
            //    Capping h3 to len=3 prevents distant h3 matches from shadowing closer
            //    length>=4 matches in BT4, and avoids redundant extension work.
            if blk_avail >= 3 {
                let hv3 = Self::calc_h3(cur_p) << 2;
                let h3p = self.h3.as_mut_ptr().add(hv3);
                let c3 = [*h3p, *h3p.add(1), *h3p.add(2), *h3p.add(3)];
                *h3p.add(3) = c3[2];
                *h3p.add(2) = c3[1];
                *h3p.add(1) = c3[0];
                *h3p = (pos + 1) as u32;
                let t3 = load_u32_le(cur_p) & 0x00FF_FFFF;
                for &p3 in &c3 {
                    if p3 == 0 {
                        break;
                    }
                    let d = (pos - (p3 as usize - 1)) as u32;
                    if d > 0 && d <= 65536 && d <= max_dist {
                        let q = src_ptr.add(p3 as usize - 1);
                        if (load_u32_le(q) & 0x00FF_FFFF) == t3 {
                            if nmatch > 0 && (*out_p.add(nmatch - 1)).dist >= d {
                                nmatch -= 1;
                            }
                            *out_p.add(nmatch) = Match { len: 3, dist: d };
                            nmatch += 1;
                            best_len = 3;
                            break;
                        }
                    }
                }
            }

            // 3. Binary Tree (BT4) search & insert (hv4 & root `cur` loaded above).
            let mut ptr0 = son_p.add(((pos & win_mask) << 1) + 1); // right subtree (> cur_p)
            let mut ptr1 = son_p.add((pos & win_mask) << 1); // left subtree (< cur_p)
            let mut len0: usize = 0;
            let mut len1: usize = 0;
            let mut depth = self.max_depth;
            let mut hit_nice = false;

            while cur > 0 && depth > 0 {
                depth -= 1;
                let cand = (cur - 1) as usize;
                if pos - cand > max_dist as usize {
                    break;
                }
                let cand_son = son_p.add((cand & win_mask) << 1);
                let pb = src_ptr.add(cand);
                // Load both children unconditionally BEFORE branching on `*pb` so the CPU
                // issues the `son` and `src` cache-line fetches in parallel (MLP=2) instead
                // of serializing `son` behind an unpredictable 50/50 branch misprediction.
                let son_left = *cand_son;
                let son_right = *cand_son.add(1);
                // Both next nodes, before the comparison picks one.
                for child in [son_left, son_right] {
                    let slot = (child.wrapping_sub(1) as usize & win_mask) << 1;
                    prefetch_t0(son_p.wrapping_add(slot).cast());
                }
                let mut len = len0.min(len1);
                if *pb.add(len) == *cur_p.add(len) {
                    while len + 8 <= bt_max_len {
                        let diff = load_u64_le(pb.add(len)) ^ load_u64_le(cur_p.add(len));
                        if diff != 0 {
                            len += (diff.trailing_zeros() >> 3) as usize;
                            break;
                        }
                        len += 8;
                    }
                    while len < bt_max_len && *pb.add(len) == *cur_p.add(len) {
                        len += 1;
                    }
                    let emit_len = len.min(blk_avail) as u32;
                    if emit_len > best_len {
                        let d = (pos - cand) as u32;
                        while nmatch > 0 && (*out_p.add(nmatch - 1)).dist >= d {
                            nmatch -= 1;
                        }
                        *out_p.add(nmatch) = Match {
                            len: emit_len,
                            dist: d,
                        };
                        nmatch += 1;
                        best_len = emit_len;
                        // Throttle remaining BT4 depth once a strong match is found to avoid
                        // hundreds of DRAM-miss tree steps chasing marginal gains.
                        if best_len >= 32 {
                            if best_len >= 128 {
                                depth = depth.min(16);
                            } else if best_len >= 64 {
                                depth = depth.min(32);
                            } else {
                                depth = depth.min(64);
                            }
                        }
                    }
                    if len >= nice_len as usize {
                        *ptr1 = son_left;
                        *ptr0 = son_right;
                        hit_nice = true;
                        break;
                    }
                    if len == bt_max_len {
                        break;
                    }
                }
                if *pb.add(len) < *cur_p.add(len) {
                    *ptr1 = cur;
                    ptr1 = cand_son.add(1);
                    cur = son_right;
                    len1 = len;
                } else {
                    *ptr0 = cur;
                    ptr0 = cand_son;
                    cur = son_left;
                    len0 = len;
                }
            }
            if !hit_nice {
                *ptr0 = 0;
                *ptr1 = 0;
            }
            self.visited = self.max_depth - depth;
        }

        // 4. Sampled tiers past the dense window (long chunks only), each match checked.
        if self.reach != 0 {
            nmatch = self.tier_matches(
                src,
                pos,
                chunk_limit,
                blk_avail,
                max_dist as usize,
                best_len,
                out,
                nmatch,
            );
        }

        // SAFETY: `out[..nmatch]` holds matches whose source `pos - dist` lies in `src` and
        // whose length stays within `blk_avail`; the extension reads below `pos + blk_avail`.
        unsafe {
            let cur_p = src_ptr.add(pos);
            let out_p = out.as_mut_ptr();
            if nmatch > 0
                && (*out_p.add(nmatch - 1)).len == nice_len
                && blk_avail > nice_len as usize
            {
                let d = (*out_p.add(nmatch - 1)).dist as usize;
                let mut len = nice_len as usize;
                let pb = cur_p.sub(d);
                while len + 8 <= blk_avail {
                    let diff = load_u64_le(pb.add(len)) ^ load_u64_le(cur_p.add(len));
                    if diff != 0 {
                        len += (diff.trailing_zeros() >> 3) as usize;
                        break;
                    }
                    len += 8;
                }
                while len < blk_avail && *pb.add(len) == *cur_p.add(len) {
                    len += 1;
                }
                (*out_p.add(nmatch - 1)).len = len as u32;
            }
        }

        nmatch
    }

    /// Inserts `pos` without collecting matches (same contract as `find_matches`).
    pub fn skip_pos(&mut self, src: &[u8], pos: usize, chunk_limit: usize, nice_len: u32) {
        assert!(pos <= chunk_limit && chunk_limit <= src.len());
        assert!(
            self.last_pos.is_none_or(|p| pos > p),
            "BTMatchFinder positions must be strictly increasing"
        );
        self.last_pos = Some(pos);
        let max_avail = chunk_limit - pos;
        if max_avail < 4 {
            return;
        }
        self.assert_tables(pos);
        if self.reach != 0 {
            self.tier_insert(src, pos);
        }
        let src_ptr = src.as_ptr();
        let win_mask = self.win_mask;

        // SAFETY: same invariants as `find_matches`: reads from `cur_p` stay below
        // `max_len <= max_avail` (`max_avail >= 4/5` guards the H2-H4/next-H4 hashes),
        // candidates satisfy `cand <= pos` once `pos - cand <= max_dist` holds, hash indices are
        // bounded per `assert_tables`, and `son` indices are `((x & win_mask) << 1) + {0,1}`.
        unsafe {
            let cur_p = src_ptr.add(pos);
            let son_p = self.son.as_mut_ptr() as *mut u32;
            let hv4 = self.calc_h4(cur_p);
            let mut cur = *self.h4.get_unchecked(hv4);
            *self.h4.get_unchecked_mut(hv4) = (pos + 1) as u32;
            let max_dist = pos.min((self.win_size - 1) as usize);
            if max_avail >= 6 {
                self.prefetch_next(src_ptr, pos, son_p);
            }
            if cur > 0 {
                let fc = (cur - 1) as usize;
                if pos - fc <= max_dist {
                    prefetch_t0(son_p.add((fc & win_mask) << 1) as *const u8);
                    prefetch_t0(src_ptr.add(fc));
                }
            }

            *self.h2.get_unchecked_mut(Self::calc_h2(cur_p)) = (pos + 1) as u32;
            let hv3 = Self::calc_h3(cur_p) << 2;
            let h3p = self.h3.as_mut_ptr().add(hv3);
            *h3p.add(3) = *h3p.add(2);
            *h3p.add(2) = *h3p.add(1);
            *h3p.add(1) = *h3p;
            *h3p = (pos + 1) as u32;

            let mut ptr0 = son_p.add(((pos & win_mask) << 1) + 1);
            let mut ptr1 = son_p.add((pos & win_mask) << 1);
            let mut len0: usize = 0;
            let mut len1: usize = 0;
            let mut depth = self.max_depth.min(16);
            let max_len = max_avail.min(nice_len as usize);

            while cur > 0 && depth > 0 {
                depth -= 1;
                let cand = (cur - 1) as usize;
                if pos - cand > max_dist {
                    break;
                }
                let cand_son = son_p.add((cand & win_mask) << 1);
                let pb = src_ptr.add(cand);
                let son_left = *cand_son;
                let son_right = *cand_son.add(1);
                // Both next nodes, before the comparison picks one.
                for child in [son_left, son_right] {
                    let slot = (child.wrapping_sub(1) as usize & win_mask) << 1;
                    prefetch_t0(son_p.wrapping_add(slot).cast());
                }
                let mut len = len0.min(len1);
                while len + 8 <= max_len {
                    let diff = load_u64_le(pb.add(len)) ^ load_u64_le(cur_p.add(len));
                    if diff != 0 {
                        len += (diff.trailing_zeros() >> 3) as usize;
                        break;
                    }
                    len += 8;
                }
                while len < max_len && *pb.add(len) == *cur_p.add(len) {
                    len += 1;
                }
                if len >= nice_len as usize {
                    *ptr1 = son_left;
                    *ptr0 = son_right;
                    return;
                }
                if len == max_len {
                    break;
                }
                if *pb.add(len) < *cur_p.add(len) {
                    *ptr1 = cur;
                    ptr1 = cand_son.add(1);
                    cur = son_right;
                    len1 = len;
                } else {
                    *ptr0 = cur;
                    ptr0 = cand_son;
                    cur = son_left;
                    len0 = len;
                }
            }
            *ptr0 = 0;
            *ptr1 = 0;
        }
    }
}

/// Walks [`BlockSearch`] advances together, each with its own cache miss under way.
const LANES: usize = 4;
/// Positions in flight at most (a power of two): hashed, and not returned yet.
const RING: usize = 32;
/// Positions hashed past the next walk to start, so that their tree roots are on their way.
const HASH_AHEAD: usize = 2;
/// Distance from the position hashed to the one whose hash heads are prefetched.
const HEAD_AHEAD: usize = 8;
/// Bytes a comparison may read past `nice_len`: 8 found equal, then a 32-byte load.
const COMPARE_PAST: usize = 40;
/// Shortest match after which `find_matches` visits fewer nodes.
const THROTTLE: u32 = 32;
/// A match this long ends the overlap: inside a long match each walk follows the one before
/// it, a byte further on. Its nodes are cached and its branches predicted, so that walks one
/// after the other are faster than walks that overlap ...
const SERIAL_ENTER: u32 = 48;
/// ... until the longest match of a position is shorter than this.
const SERIAL_STAY: u32 = 32;
/// Positions in flight after walks were undone: the next match the caller skips is often near,
/// and makes the walks past it useless.
const RESTART_WINDOW: usize = 2;
/// Positions counted between two decisions whether walks overlap (`overlap_pays`).
const SPAN: usize = 1024;
/// The decision weighs the time that overlapped walks save at a node against what they cost, in
/// 16ths of that time (fitted to the time of the chunks of the test corpus): to start a walk and
/// return its position, ...
const GAIN_NODE: usize = 16;
const COST_WALK: usize = 9;
/// ... more for each halving of a tree below `2^COST_TREE_BITS` positions, whose nodes are
/// cached, ...
const COST_HALVING: usize = 2;
const COST_TREE_BITS: usize = 21;
/// ... at a node of a walk that advances alone, as the next one waits for its H4 bucket or for
/// room in the ring, ...
const COST_LONE: usize = 4;
/// ... and when the walks past a match the caller skips, or past a walk to redo, are undone.
const COST_UNDONE: usize = 128;

/// Whether overlapped walks save time where `searched` positions visit `fresh` nodes
/// (`BlockSearch::fresh`) of a tree of `tree` positions, and lose `stalls`.
fn overlap_pays(tree: usize, searched: usize, fresh: usize, stalls: usize) -> bool {
    let halvings = COST_TREE_BITS.saturating_sub(tree.ilog2() as usize);
    GAIN_NODE * fresh >= (COST_WALK + COST_HALVING * halvings) * searched + stalls
}

/// The tree the walks run in, and the bytes it sorts.
#[derive(Clone, Copy)]
struct TreeRef {
    src: *const u8,
    son: *mut MaybeUninit<u32>,
    win_mask: u32,
    nice_len: u32,
    skip_len: u32,
}

/// A `son` slot a walk opened, and what it held: the node the walk visited next.
#[derive(Clone, Copy, Default)]
struct Opened {
    slot: u32,
    node: u32,
}

/// A position in flight: its walk down the tree, and what its hash updates replaced.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Walk {
    /// The bytes of the position.
    cur_p: *const u8,
    /// Past its last tree match; the entry before holds the length to beat.
    out: *mut Match,
    /// Past the slots it opened, one per node visited, and where the walk must end.
    log: *mut Opened,
    log_end: *mut Opened,
    /// Node to visit next, plus one.
    cur: u32,
    /// The position, plus one.
    pos1: u32,
    max_dist: u32,
    /// Bytes the next node has in common with the position at least.
    len_min: u32,
    /// Open slots for the nodes after the position in byte order (0) and before it (1).
    slot: [u32; 2],
    /// Common length of the last node on each of these sides.
    len: [u32; 2],
    // The next cache line: what starts the walk, returns the position, or undoes it.
    ended: bool,
    /// The walk met a node whose slots a younger position may have taken over.
    edge: bool,
    hv4: u32,
    hv2: u32,
    hv3: u32,
    old4: u32,
    old2: u32,
    old3: [u32; 4],
    /// The position's own two slots before it took them (uninitialized on their first use).
    old_own: [MaybeUninit<u32>; 2],
    /// Distances of the H2 and H3 matches (`u32::MAX`: none).
    d2: u32,
    d3: u32,
    /// The first of the slots it opened.
    log_start: *mut Opened,
}

const _: () = assert!(core::mem::size_of::<Walk>() == 128);

impl Walk {
    const EMPTY: Walk = Walk {
        cur_p: core::ptr::null(),
        out: core::ptr::null_mut(),
        log: core::ptr::null_mut(),
        log_end: core::ptr::null_mut(),
        cur: 0,
        pos1: 0,
        max_dist: 0,
        len_min: 0,
        slot: [0; 2],
        len: [0; 2],
        ended: true,
        edge: false,
        hv4: 0,
        hv2: 0,
        hv3: 0,
        old4: 0,
        old2: 0,
        old3: [0; 4],
        old_own: [MaybeUninit::uninit(); 2],
        d2: 0,
        d3: 0,
        log_start: core::ptr::null_mut(),
    };

    /// Slots the walk opened: one at every node visited, but one where it ends at `nice_len`.
    #[inline(always)]
    fn opened(&self) -> usize {
        (self.log as usize - self.log_start as usize) / core::mem::size_of::<Opened>()
    }

    /// Ends the walk: its open slots take `after` and `before`.
    ///
    /// # Safety
    /// The walk runs in the tree `son`.
    #[inline(always)]
    unsafe fn close(&mut self, son: *mut MaybeUninit<u32>, after: u32, before: u32) {
        // SAFETY: both slots belong to nodes of the tree.
        unsafe {
            *son.add(self.slot[0] as usize) = MaybeUninit::new(after);
            *son.add(self.slot[1] as usize) = MaybeUninit::new(before);
        }
        self.ended = true;
    }

    /// Visits one node; false when the walk ended. A long match lowers `hold`, the position
    /// from which on no walk starts: to the next position if the caller will skip it, or to
    /// `next_hash`, past the positions already hashed, if walks no longer pay to overlap.
    ///
    /// # Safety
    /// The walk is under way in the tree `t`: `cur` is the position (plus one) of a node of its
    /// bucket at most `max_dist` back, both slots of which are written.
    #[inline(always)]
    unsafe fn step(&mut self, t: &TreeRef, hold: &mut usize, next_hash: usize) -> bool {
        // SAFETY: the node lies before the position, which has `nice_len + COMPARE_PAST` bytes
        // in the chunk, and `len_min < nice_len`. Node slots are below `son.len()`
        // (`assert_tables`). A walk opens one slot and finds one match per node at most, and
        // `log_end` stops it after `max_depth` nodes.
        unsafe {
            let (cur, pos1) = (self.cur, self.pos1);
            let node = (((cur - 1) & t.win_mask) as usize) << 1;
            let node_p = t.src.add(cur as usize - 1);
            let mut len = self.len_min as usize;
            let mut a = load_u64_le(node_p.add(len));
            let mut b = load_u64_le(self.cur_p.add(len));
            if a == b {
                len = equal_from(node_p, self.cur_p, len + 8, t.nice_len as usize);
                a = u64::from(*node_p.add(len));
                b = u64::from(*self.cur_p.add(len));
            }
            // The first byte that differs (any byte when `len >= nice_len`).
            let bit = (a ^ b).trailing_zeros() & 56;
            len += (bit >> 3) as usize;
            let len = len as u32;
            let before = usize::from(((a >> bit) as u8) < ((b >> bit) as u8));
            // Always written, kept when longer.
            let out = self.out;
            *out = Match { len, dist: pos1 - cur };
            let better = len > (*out.sub(1)).len;
            self.out = out.add(usize::from(better));
            if better & (len >= THROTTLE) {
                // Out of the way of the other steps, whose instructions are what limits the walks.
                core::hint::cold_path();
                let emit = len.min(t.nice_len);
                (*out).len = emit;
                // The nodes `find_matches` still visits after such a match, this one included.
                let rest = if emit >= 128 {
                    17
                } else if emit >= 64 {
                    33
                } else {
                    65
                };
                self.log_end = self.log_end.min(self.log.wrapping_add(rest));
                if emit >= t.skip_len {
                    *hold = (*hold).min(pos1 as usize);
                } else if emit >= SERIAL_ENTER {
                    *hold = (*hold).min(next_hash);
                }
                if len >= t.nice_len {
                    let [before, after] = [*t.son.add(node), *t.son.add(node + 1)];
                    self.close(t.son, after.assume_init(), before.assume_init());
                    return false;
                }
            }

            // The node goes to its side of the position, and the walk to the node's child on
            // the other one: byte order decides, without a branch.
            let child = node | before;
            let next = (*t.son.add(child)).assume_init();
            *self.log = Opened { slot: child as u32, node: next };
            self.log = self.log.add(1);
            *t.son.add(self.slot[before] as usize) = MaybeUninit::new(cur);
            self.slot[before] = child as u32;
            self.len[before] = len;
            let d = pos1.wrapping_sub(next);
            if self.log == self.log_end || d > self.max_dist {
                self.edge = self.log != self.log_end && next != 0 && d <= t.win_mask;
                self.close(t.son, 0, 0);
                return false;
            }
            self.cur = next;
            self.len_min = len.min(self.len[before ^ 1]);
            prefetch_t0(t.son.add((((next - 1) & t.win_mask) as usize) << 1).cast());
            prefetch_t0(t.src.add(next as usize - 1).add(self.len_min as usize));
            true
        }
    }
}

/// The walks under way.
#[derive(Clone, Copy)]
struct Lanes {
    active: usize,
    /// Where they are in the ring, in bytes, so that a step need not scale an index.
    walk: [usize; LANES],
    /// Their H4 buckets (`u32::MAX`: none).
    hv4: [u32; LANES],
}

impl Lanes {
    const IDLE: Lanes = Lanes { active: 0, walk: [0; LANES], hv4: [u32::MAX; LANES] };

    #[inline(always)]
    fn take(&mut self, walk: usize, hv4: u32) {
        let l = self.active;
        assert!(l < LANES);
        self.walk[l] = walk;
        self.hv4[l] = hv4;
        self.active = l + 1;
    }

    /// Frees lane `l`, which the last one replaces.
    #[inline(always)]
    fn free(&mut self, l: usize) {
        let last = self.active - 1;
        assert!(l <= last && last < LANES);
        self.walk[l] = self.walk[last];
        self.hv4[l] = self.hv4[last];
        self.hv4[last] = u32::MAX;
        self.active = last;
    }

    #[inline(always)]
    fn holds(&self, hv4: u32) -> bool {
        self.hv4.iter().fold(false, |held, &h| held | (h == hv4))
    }
}

/// The match search of one block, `LANES` tree walks at a time.
///
/// A BT4 walk waits for one node after the other. Here the walks of consecutive positions
/// advance in turn, a node each, so that their cache misses overlap. `matches_at` still
/// returns what `find_matches` returns for the same calls, and leaves the same tables:
///
/// - The hash heads are read and updated in position order, ahead of the walks.
/// - A walk only touches the nodes of its own H4 bucket. Walks start in position order, and
///   none starts while an active one holds its bucket.
/// - The sampled tiers, the extension past `nice_len` and `last_pos` wait for the position to
///   be returned, in order.
/// - What a position in flight replaced is logged. When the caller skips over positions or
///   ends the block early, the younger positions are undone, the youngest first.
/// - The youngest positions in flight take over the slots of the oldest ones in the window. A
///   walk that comes that far back is undone when its position is returned, and done again
///   with nothing else in flight.
///
/// Walks overlap only where that pays. The rules (`SERIAL_ENTER`, `overlap_pays`) count positions,
/// nodes and stalls, never time, and the matches are the same either way.
pub(super) struct BlockSearch<'a> {
    mf: &'a mut BTMatchFinder,
    src: &'a [u8],
    chunk_limit: usize,
    blk_limit: usize,
    nice_len: u32,
    skip_len: u32,
    /// Positions from here on do not overlap: a comparison could leave their block.
    end: usize,
    /// Next position to return, next to start its walk, next to hash.
    head: usize,
    next_walk: usize,
    next_hash: usize,
    /// No walk starts from this position on until `head` gets there.
    hold: usize,
    /// Positions in flight allowed.
    window: usize,
    /// The next position is searched on its own: walks do not overlap at present, or not inside
    /// the long match found before it.
    alone: bool,
    /// Positions of the present span so far: not those with a match of `SERIAL_STAY` bytes, as
    /// walks do not overlap inside a long one.
    counted: usize,
    /// What the walks lost in the span to waits and undoing (`COST_LONE`, `COST_UNDONE`).
    stalls: usize,
    /// Tree nodes visited in the span, but by walks that found the same match as the walk before
    /// them, a byte further on: their nodes lie next to those that it loaded.
    fresh: usize,
    /// Distance of the longest match of the position before. Without one it is 1, not 0, so that
    /// a position without a match never seems to repeat another.
    last_dist: u32,
    lanes: Lanes,
    walks: [Walk; RING],
    /// Matches and logs of the positions in flight, `stride` entries each.
    found: Vec<Match>,
    log: Vec<Opened>,
    stride: usize,
    /// Matches of a position searched on its own, past an empty one.
    tmp: &'a mut [Match],
}

impl BTMatchFinder {
    /// `calc_h3` of a position from its first four bytes.
    #[inline(always)]
    fn hash3(v: u32) -> usize {
        ((v & 0x00FF_FFFF).wrapping_mul(2654435761u32) >> (32 - Self::H3_BITS)) as usize
    }

    /// `calc_h4` of a position from its first four bytes.
    #[inline(always)]
    fn hash4(&self, v: u32) -> usize {
        (v.wrapping_mul(2654435761u32) >> (32 - self.h4_bits)) as usize
    }

    /// Entries a position in flight needs in `found` and in `log`: an odd number of cache
    /// lines, so that the entries of all positions fall into different cache sets.
    fn walk_stride(depth: usize) -> usize {
        ((depth + BlockSearch::FRONT + TIER_MAX_OUT).div_ceil(8) | 1) * 8
    }

    /// Starts the search of `blk_pos..blk_limit`, in a chunk that ends at `chunk_limit`. The
    /// caller skips over every match of at least `skip_len` bytes; `tmp` is scratch space
    /// for `max_depth + 7` matches.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_block<'a>(
        &'a mut self,
        src: &'a [u8],
        blk_pos: usize,
        blk_limit: usize,
        chunk_limit: usize,
        nice_len: u32,
        skip_len: u32,
        tmp: &'a mut [Match],
    ) -> BlockSearch<'a> {
        assert!(blk_pos <= blk_limit && blk_limit <= chunk_limit && chunk_limit <= src.len());
        assert!(
            self.last_pos.is_none_or(|p| blk_pos > p),
            "BTMatchFinder positions must be strictly increasing"
        );
        assert!(tmp.len() > self.max_depth as usize + 6, "no room for the matches of a position");
        tmp[0] = Match::default();
        if blk_pos < blk_limit {
            self.assert_tables(blk_limit - 1);
        }
        let nice = nice_len as usize;
        let mut end = blk_limit.saturating_sub(nice).min(chunk_limit.saturating_sub(nice + COMPARE_PAST));
        let overlaps = nice_len >= THROTTLE
            && self.max_depth > 0
            && self.win_size as usize > 2 * RING
            && chunk_limit < u32::MAX as usize;
        #[cfg(test)]
        let overlaps = overlaps && probe::mode() != probe::Mode::Sequential;
        #[cfg(test)]
        {
            self.paused = probe::pauses(self.paused, self.paused);
        }
        if !overlaps {
            end = blk_pos;
        }
        let mut search = BlockSearch {
            src,
            chunk_limit,
            blk_limit,
            nice_len,
            skip_len,
            end,
            head: blk_pos,
            next_walk: blk_pos,
            next_hash: blk_pos,
            hold: usize::MAX,
            window: RING,
            alone: self.paused,
            counted: 0,
            stalls: 0,
            fresh: 0,
            last_dist: 0,
            lanes: Lanes::IDLE,
            walks: [Walk::EMPTY; RING],
            found: core::mem::take(&mut self.walk_found),
            log: core::mem::take(&mut self.walk_log),
            stride: Self::walk_stride(self.max_depth as usize),
            tmp,
            mf: self,
        };
        if !search.alone {
            search.make_room();
        }
        search
    }
}

impl BlockSearch<'_> {
    /// Entries of `found` in front of the tree matches of a position: the H2 and H3 matches.
    const FRONT: usize = 2;

    /// Sizes `found` and `log`, before the first walks that overlap.
    fn make_room(&mut self) {
        let len = RING * self.stride;
        if self.found.len() < len {
            self.found.resize(len, Match::default());
            self.log.resize(len, Opened::default());
        }
    }

    /// The matches `find_matches` returns at `pos`: the next position, or a later one when
    /// the caller skipped some.
    #[inline(always)]
    pub(super) fn matches_at(&mut self, pos: usize) -> &[Match] {
        if pos != self.head {
            self.move_to(pos);
        }
        if self.alone || pos >= self.end || !self.walk_ends(pos) {
            return self.search_alone(pos);
        }
        let i = pos % RING;
        let w = &self.walks[i];

        // The H2 and H3 matches go in front of the tree matches, unless a longer match is as
        // near.
        let (d2, d3, out, nodes) = (w.d2, w.d3, w.out as usize, w.opened());
        let found = &mut self.found[i * self.stride..][..self.stride];
        let tree = (out - found[Self::FRONT..].as_ptr() as usize) / core::mem::size_of::<Match>();
        let best_len = found[Self::FRONT + tree - 1].len;
        let d0 = if tree > 0 { found[Self::FRONT].dist } else { u32::MAX };
        let mut first = Self::FRONT;
        found[first - 1] = Match { len: 3, dist: d3 };
        first -= usize::from(d3 < d0);
        found[first - 1] = Match { len: 2, dist: d2 };
        first -= usize::from(d2 < d3.min(d0));
        let found = &mut found[first..];
        let mut nmatch = Self::FRONT - first + tree;

        let blk_avail = self.blk_limit - pos;
        if self.mf.reach != 0 {
            let max_dist = pos.min(self.mf.win_mask);
            nmatch = self.mf.tier_matches(
                self.src,
                pos,
                self.chunk_limit,
                blk_avail,
                max_dist,
                best_len,
                found,
                nmatch,
            );
        }
        let (mut longest, mut dist) = (0, 0);
        if let Some(last) = found[..nmatch].last_mut() {
            if last.len == self.nice_len {
                let (at, nice) = (pos - last.dist as usize, self.nice_len as usize);
                last.len += common_prefix(
                    &self.src[at + nice..at + blk_avail],
                    &self.src[pos + nice..pos + blk_avail],
                ) as u32;
            }
            (longest, dist) = (last.len, last.dist);
        }
        self.count(longest, dist, nodes);

        self.mf.last_pos = Some(pos);
        self.head = pos + 1;
        self.window = (self.window + 1).min(RING);
        if longest >= self.skip_len {
            self.cancel(pos + 1);
            self.window = RESTART_WINDOW;
            self.stalls += COST_UNDONE;
            self.alone = self.mf.paused;
        } else if self.head == self.hold {
            self.hold = usize::MAX;
            self.alone = longest >= SERIAL_STAY || self.mf.paused;
        }
        &self.found[i * self.stride + first..][..nmatch]
    }

    /// Advances the walks until that of `pos`, the next position, has ended. False when it has to
    /// be done again, with nothing else in flight.
    #[inline(always)]
    fn walk_ends(&mut self, pos: usize) -> bool {
        let i = pos % RING;
        if pos >= self.next_walk || !self.walks[i].ended {
            self.run();
        }
        if self.walks[i].edge {
            #[cfg(test)]
            probe::count(|c| c.edges += 1);
            self.cancel(pos);
            self.window = RESTART_WINDOW;
            self.stalls += COST_UNDONE;
            return false;
        }
        true
    }

    /// Inserts `pos` without looking for matches (`BTMatchFinder::skip_pos`).
    pub(super) fn skip_pos(&mut self, pos: usize) {
        self.move_to(pos);
        self.mf.skip_pos(self.src, pos, self.chunk_limit, self.nice_len);
        self.move_to(pos + 1);
    }

    /// Makes `pos` the next position. Those from `head` on, if any, are not inserted.
    fn move_to(&mut self, pos: usize) {
        assert!(pos >= self.head, "BlockSearch positions must be increasing");
        if self.next_hash > self.head {
            self.cancel(self.head);
        }
        self.head = pos;
        self.next_walk = pos;
        self.next_hash = pos;
    }

    /// `matches_at` for the next position, with nothing in flight.
    #[inline(always)]
    fn search_alone(&mut self, pos: usize) -> &[Match] {
        #[cfg(test)]
        probe::count(|c| c.alone += 1);
        assert!(pos < self.blk_limit, "BlockSearch position past its block");
        let out = &mut self.tmp[1..];
        // SAFETY: `search_block` made the checks of `find_matches` for every position of the
        // block, and `head` never goes back.
        let nmatch = unsafe {
            self.mf.find_matches_at(self.src, pos, self.chunk_limit, self.blk_limit, self.nice_len, out)
        };
        self.head = pos + 1;
        let Match { len: longest, dist } = self.tmp[nmatch];
        self.count(longest, dist, self.mf.visited as usize);
        if self.counted >= SPAN {
            self.end_span();
        }
        if self.mf.paused {
            self.alone = true;
        } else {
            self.resume(longest);
        }
        &self.tmp[1..=nmatch]
    }

    /// Counts a position searched, for `end_span`: its longest match, and the nodes visited.
    #[inline(always)]
    fn count(&mut self, longest: u32, dist: u32, nodes: usize) {
        if longest < SERIAL_STAY {
            self.fresh += if dist == self.last_dist { 0 } else { nodes };
            self.counted += 1;
        }
        self.last_dist = dist.max(1);
    }

    /// Whether walks overlap again after a position searched on its own.
    #[inline(never)]
    fn resume(&mut self, longest: u32) {
        let from = if self.alone { SERIAL_STAY } else { SERIAL_ENTER };
        self.alone = (from..self.skip_len).contains(&longest);
        self.next_walk = self.head;
        self.next_hash = self.head;
        if longest >= self.skip_len {
            self.window = RESTART_WINDOW;
            self.stalls += COST_UNDONE;
        }
    }

    /// Decides whether the walks of the next span overlap.
    #[cold]
    #[inline(never)]
    fn end_span(&mut self) {
        let paused = !overlap_pays(self.mf.son.len() / 2, self.counted, self.fresh, self.stalls);
        #[cfg(test)]
        let paused = probe::pauses(paused, self.mf.paused);
        #[cfg(test)]
        probe::count(|c| c.pauses += usize::from(paused));
        self.mf.paused = paused;
        if !paused {
            self.make_room();
        }
        self.counted = 0;
        self.fresh = 0;
        // Walks that do not overlap do not stall: what the last ones lost counts for a while.
        self.stalls = if paused { self.stalls / 2 } else { 0 };
    }

    /// Undoes the positions from `from` on, the youngest first.
    #[inline(never)]
    fn cancel(&mut self, from: usize) {
        #[cfg(test)]
        probe::count(|c| {
            let walks = self.next_walk.saturating_sub(from);
            c.undone += walks;
            c.most_undone = c.most_undone.max(walks);
        });
        for pos in (from..self.next_hash).rev() {
            let i = pos % RING;
            let w = &self.walks[i];
            for &Opened { slot, node } in &self.log[i * self.stride..][..w.opened()] {
                self.mf.son[slot as usize] = MaybeUninit::new(node);
            }
            let own = (pos & self.mf.win_mask) << 1;
            self.mf.son[own..own + 2].copy_from_slice(&w.old_own);
            self.mf.h3[w.hv3 as usize..][..4].copy_from_slice(&w.old3);
            self.mf.h2[w.hv2 as usize] = w.old2;
            self.mf.h4[w.hv4 as usize] = w.old4;
        }
        self.lanes = Lanes::IDLE;
        self.next_walk = from;
        self.next_hash = from;
        self.hold = usize::MAX;
    }

    /// Reads and updates the hash heads for the position `next_hash`, and readies its walk.
    ///
    /// # Safety
    /// `next_hash < end`, and the ring slot of the position is free.
    #[inline(always)]
    unsafe fn hash_next(&mut self) {
        let pos = self.next_hash;
        self.next_hash = pos + 1;
        let pos1 = (pos + 1) as u32;
        let i = pos % RING;
        let mf = &mut *self.mf;
        // SAFETY: `end` leaves `nice_len + COMPARE_PAST >= HEAD_AHEAD + 4` bytes past `pos`.
        // The hashes and the position's own slots are below the table sizes `assert_tables`
        // checked. An H3 candidate lies before `pos` once its distance passed. `found` and
        // `log` hold `RING * stride` entries, and `stride >= max_depth + FRONT`.
        unsafe {
            let src = self.src.as_ptr();
            let cur_p = src.add(pos);
            // The heads of a later position are on their way ...
            let later = load_u32_le(cur_p.add(HEAD_AHEAD));
            prefetch_t0(mf.h4.as_ptr().add(mf.hash4(later)).cast());
            prefetch_t0(mf.h3.as_ptr().add(BTMatchFinder::hash3(later) << 2).cast());
            let v = load_u32_le(cur_p);
            let hv4 = mf.hash4(v);
            let root = core::mem::replace(mf.h4.get_unchecked_mut(hv4), pos1);
            // ... and now the tree root of this one.
            let cand = root.wrapping_sub(1) as usize;
            prefetch_t0(mf.son.as_ptr().wrapping_add((cand & mf.win_mask) << 1).cast());
            prefetch_t0(src.wrapping_add(cand));

            let max_dist = pos.min(mf.win_mask) as u32;
            let hv2 = (v & 0xFFFF) as usize;
            let p2 = core::mem::replace(mf.h2.get_unchecked_mut(hv2), pos1);
            let d2 = pos1.wrapping_sub(p2);
            let has2 = d2 <= max_dist.min(1024);
            let hv3 = BTMatchFinder::hash3(v) << 2;
            let row = &mut *mf.h3.as_mut_ptr().add(hv3).cast::<[u32; 4]>();
            let old3 = *row;
            *row = [pos1, old3[0], old3[1], old3[2]];
            let mut d3 = u32::MAX;
            for p3 in old3 {
                let d = pos1.wrapping_sub(p3);
                // The older ones are farther.
                if d > max_dist.min(65536) {
                    break;
                }
                if (load_u32_le(src.add(p3 as usize - 1)) ^ v) & 0x00FF_FFFF == 0 {
                    d3 = d;
                    break;
                }
            }
            let best_len = if d3 != u32::MAX { 3 } else { 1 + u32::from(has2) };

            let out = self.found.as_mut_ptr().add(i * self.stride + Self::FRONT);
            *out.sub(1) = Match { len: best_len, dist: 0 };
            let log = self.log.as_mut_ptr().add(i * self.stride);
            let own = (pos & mf.win_mask) << 1;
            self.walks[i] = Walk {
                cur_p,
                out,
                log,
                log_end: log.add(mf.max_depth as usize),
                cur: root,
                pos1,
                // Younger positions take over the slots of the `RING` positions farther back.
                max_dist: pos.min(mf.win_mask - RING) as u32,
                len_min: 0,
                slot: [own as u32 + 1, own as u32],
                len: [0; 2],
                ended: false,
                edge: false,
                hv4: hv4 as u32,
                hv2: hv2 as u32,
                hv3: hv3 as u32,
                old4: root,
                old2: p2,
                old3,
                old_own: [*mf.son.get_unchecked(own), *mf.son.get_unchecked(own + 1)],
                d2: if has2 { d2 } else { u32::MAX },
                d3,
                log_start: log,
            };
        }
    }

    /// Starts the next walk that has a node to visit, hashing positions as needed; false when
    /// none may start now.
    ///
    /// # Safety
    /// `son` is the tree of the finder.
    #[inline(always)]
    unsafe fn start(&mut self, son: *mut MaybeUninit<u32>, lanes: &mut Lanes, hold: &mut usize) -> bool {
        loop {
            let limit = self.end.min(self.head + self.window).min(*hold);
            if self.next_walk >= limit {
                return false;
            }
            while self.next_hash < limit && self.next_hash <= self.next_walk + HASH_AHEAD {
                // SAFETY: `limit <= end`, and `window <= RING` positions are in flight.
                unsafe { self.hash_next() };
            }
            let i = self.next_walk % RING;
            let w = &mut self.walks[i];
            if lanes.holds(w.hv4) {
                #[cfg(test)]
                probe::count(|c| c.clashes += 1);
                return false;
            }
            self.next_walk += 1;
            let d = w.pos1.wrapping_sub(w.cur);
            if d <= w.max_dist {
                lanes.take(i * core::mem::size_of::<Walk>(), w.hv4);
                return true;
            }
            w.edge = w.cur != 0 && d as usize <= self.mf.win_mask;
            // SAFETY: the walk is in `son`, and has its own two slots open.
            unsafe { w.close(son, 0, 0) };
        }
    }

    /// Takes the walk at the offset `at` to its end, and returns the new `hold`.
    ///
    /// # Safety
    /// The walk is under way in the tree `t`.
    #[inline(never)]
    unsafe fn finish(&mut self, at: usize, t: &TreeRef, mut hold: usize) -> usize {
        let w = &mut self.walks[at / core::mem::size_of::<Walk>()];
        let before = w.opened();
        // SAFETY: as the caller says.
        while unsafe { w.step(t, &mut hold, self.next_hash) } {}
        self.stalls += COST_LONE * (w.opened() - before);
        hold
    }

    /// Advances the walks until the one of `head` has ended and no other can start.
    #[inline(never)]
    fn run(&mut self) {
        let tree = TreeRef {
            src: self.src.as_ptr(),
            son: self.mf.son.as_mut_ptr(),
            win_mask: self.mf.win_mask as u32,
            nice_len: self.nice_len,
            skip_len: self.skip_len,
        };
        if self.counted >= SPAN {
            self.end_span();
        }
        if self.mf.paused {
            // The positions in flight are the last ones to overlap.
            self.hold = self.hold.min(self.next_hash.max(self.head + 1));
        }
        let head = self.head % RING;
        // On the stack, where the loop below reaches them with short addresses.
        let (mut lanes, mut hold) = (self.lanes, self.hold);
        loop {
            // SAFETY: `son` is the tree of the finder.
            while lanes.active < LANES && unsafe { self.start(tree.son, &mut lanes, &mut hold) } {}
            if lanes.active < LANES && self.walks[head].ended {
                break;
            }
            assert!(lanes.active > 0, "the oldest walk is lost");
            let next_hash = self.next_hash;
            // Until the only walk under way ends, no other can start.
            let mut ended = lanes.active == 1;
            if ended {
                // SAFETY: that walk runs in `tree`.
                hold = unsafe { self.finish(lanes.walk[0], &tree, hold) };
                lanes.free(0);
            }
            while !ended {
                let mut l = 0;
                while l < lanes.active {
                    // SAFETY: `l < active <= LANES`, a lane holds the offset of a walk under
                    // way, and that walk runs in `tree`.
                    let going = unsafe {
                        let at = *lanes.walk.get_unchecked(l);
                        (*self.walks.as_mut_ptr().byte_add(at)).step(&tree, &mut hold, next_hash)
                    };
                    if going {
                        l += 1;
                    } else {
                        lanes.free(l);
                        ended = true;
                    }
                }
            }
            if hold != usize::MAX {
                // The walks past `hold` will be undone.
                let mut l = 0;
                while l < lanes.active {
                    let i = lanes.walk[l] / core::mem::size_of::<Walk>();
                    if self.walks[i].pos1 as usize > hold {
                        lanes.free(l);
                    } else {
                        l += 1;
                    }
                }
            }
        }
        self.lanes = lanes;
        self.hold = hold;
    }
}

impl Drop for BlockSearch<'_> {
    /// Undoes the positions the caller did not ask for.
    fn drop(&mut self) {
        self.cancel(self.head);
        self.mf.walk_found = core::mem::take(&mut self.found);
        self.mf.walk_log = core::mem::take(&mut self.log);
    }
}

/// First offset from `len` on where `a` and `b` differ, or an offset from `max` to `max + 39`.
///
/// # Safety
/// `a` and `b` must be valid for reads of `max + 40` bytes, and `len < max + 8`.
#[inline(always)]
unsafe fn equal_from(a: *const u8, b: *const u8, mut len: usize, max: usize) -> usize {
    // SAFETY: every load but the first starts below `max`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};
        loop {
            let va = _mm256_loadu_si256(a.add(len).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.add(len).cast::<__m256i>());
            let differ = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32);
            if differ != 0 {
                return len + differ.trailing_zeros() as usize;
            }
            len += 32;
            if len >= max {
                return len;
            }
        }
    }
    // SAFETY: as above.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    unsafe {
        loop {
            let differ = load_u64_le(a.add(len)) ^ load_u64_le(b.add(len));
            if differ != 0 {
                return len + (differ.trailing_zeros() >> 3) as usize;
            }
            len += 8;
            if len >= max {
                return len;
            }
        }
    }
}

/// How the tests of the search have it go about its walks, and what it went through, on their own
/// thread.
#[cfg(test)]
pub(super) mod probe {
    use core::cell::Cell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::cl) enum Mode {
        /// As outside the tests: walks overlap where that pays.
        ByRule,
        /// Walks overlap wherever they can.
        Overlapped,
        /// The walks of every other span overlap.
        Alternating,
        /// The reference: `find_matches` at every position, and plain lookups of the tiers.
        Sequential,
    }

    /// What `BlockSearch` went through since the last `take`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(in crate::cl) struct Counts {
        /// Walks that waited for their H4 bucket.
        pub(in crate::cl) clashes: usize,
        /// Walks done again: they came to the slots of the oldest positions in the window.
        pub(in crate::cl) edges: usize,
        /// Walks undone, in all and at once.
        pub(in crate::cl) undone: usize,
        pub(in crate::cl) most_undone: usize,
        /// Positions searched with nothing else in flight.
        pub(in crate::cl) alone: usize,
        /// Spans after which walks did not overlap.
        pub(in crate::cl) pauses: usize,
    }

    thread_local! {
        static MODE: Cell<Mode> = const { Cell::new(Mode::ByRule) };
        /// Of each mode.
        static COUNTS: Cell<[Counts; 4]> = Cell::default();
    }

    /// Runs `f` with the searches of this thread in `mode`.
    pub(in crate::cl) fn with<T>(mode: Mode, f: impl FnOnce() -> T) -> T {
        let before = MODE.replace(mode);
        let result = f();
        MODE.set(before);
        result
    }

    pub(in crate::cl) fn mode() -> Mode {
        MODE.get()
    }

    /// Whether the mode has walks not overlap where the rule says `rule`, after a span in which
    /// they did not if `paused`.
    pub(in crate::cl) fn pauses(rule: bool, paused: bool) -> bool {
        match mode() {
            Mode::ByRule => rule,
            Mode::Overlapped => false,
            Mode::Alternating => !paused,
            Mode::Sequential => true,
        }
    }

    pub(in crate::cl) fn count(event: impl FnOnce(&mut Counts)) {
        let mut counts = COUNTS.get();
        event(&mut counts[mode() as usize]);
        COUNTS.set(counts);
    }

    pub(in crate::cl) fn take(mode: Mode) -> Counts {
        let mut counts = COUNTS.get();
        let taken = core::mem::take(&mut counts[mode as usize]);
        COUNTS.set(counts);
        taken
    }
}

/// Build dynamic top-K prev_byte -> context map (`0..K-1` for top K, `K` for fallback).
pub fn build_prev_ctx_map(
    prev_cnt: &[u32; 256],
    max_k: usize,
    prev_to_ctx: &mut [u8; 256],
    ctx_list: &mut [u8; 64],
) -> usize {
    let mut order: [usize; 256] = core::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| prev_cnt[b].cmp(&prev_cnt[a]).then_with(|| a.cmp(&b)));
    let mut k = 0;
    while k < max_k && prev_cnt[order[k]] >= 16 {
        k += 1;
    }
    if k == 0 {
        k = 1;
    }
    prev_to_ctx.fill(k as u8);
    for i in 0..k {
        prev_to_ctx[order[i]] = i as u8;
        ctx_list[i] = order[i] as u8;
    }
    k
}

/// Log-scaled length coding (48 symbols: 0..7 exact, 8..47 2 slots/pow2 with eb=1..20 -> covers up to 4 MB+).
pub struct LenTables {
    pub base: [u32; 48],
    pub ebits: [u8; 48],
}

pub const LEN_TABLES: LenTables = {
    let mut base = [0u32; 48];
    let mut ebits = [0u8; 48];
    let mut s = 0;
    while s < 8 {
        base[s] = s as u32;
        ebits[s] = 0;
        s += 1;
    }
    let mut cur: u32 = 8;
    while s < 48 {
        let eb = (s - 6) >> 1;
        base[s] = cur;
        ebits[s] = eb as u8;
        cur += 1u32 << eb;
        s += 1;
    }
    LenTables { base, ebits }
};

#[inline(always)]
pub fn len_to_slot(v: u32) -> (u8, u32, u8) {
    if v < 8 {
        return (v as u8, 0, 0);
    }
    let x = v - 4;
    let lg = 31 - x.leading_zeros();
    let eb = lg - 1;
    // `s <= 47` statically, so these 48-entry lookups compile without bounds checks.
    let s = ((lg << 1) + ((x >> eb) & 1) + 4).min(47) as usize;
    let eb_u8 = LEN_TABLES.ebits[s];
    let extra_val = v - LEN_TABLES.base[s];
    (s as u8, extra_val, eb_u8)
}

/// Q6 fixed-point bit cost (64 = 1.0 bit; fits 2 MB block prices in `u32` without overflow).
pub const PRICE_SCALE: u32 = 64;

/// 2-bit class of `prev2` for Order-2 clustered literal contexts (`lit_mode == 2`, headers `0xC1..=0xC4`):
/// `0` = control/space (`<= 0x20`), `1` = ASCII digit/punctuation, `2` = ASCII letter, `3` = high byte (`>= 0x80`).
pub const PREV2_CLS4: [u8; 256] = {
    let mut t = [1u8; 256];
    let mut b = 0usize;
    while b < 256 {
        t[b] = if b <= 0x20 {
            0
        } else if (b >= b'A' as usize && b <= b'Z' as usize)
            || (b >= b'a' as usize && b <= b'z' as usize)
        {
            2
        } else if b >= 0x80 {
            3
        } else {
            1
        };
        b += 1;
    }
    t
};

#[derive(Clone)]
pub struct PriceModel {
    pub lit: [[u16; 256]; 64],
    pub ctx_map: [u8; 256],
    pub o2_ctx_map: Box<[u8; 1024]>,
    pub tok_dp: [[[[u16; 12]; 5]; 4]; 8],
    pub short_rep_dp: [[u16; 4]; 8],
    pub tok_ctx_mode: u8,
    pub tok_prev_map: [u8; 256],
    pub off_slot: [[u16; 64]; 4],
    pub align4: [u16; 16],
    pub extra_ll: [u16; 48],
    pub extra_ml: [u16; 48],
    pub extra_ml_lut: [u16; 36],
    pub extra_ll_inc: [i16; 36],
    pub lit_mode: u8,
    pub pos_sub_mask: u8,
    pub pos_sub_sh: u8,
    pub pos_sub_prev_sh: u8,
    pub use_align4: bool,
}

impl PriceModel {
    pub fn new_default(align4_en: bool) -> Box<Self> {
        let mut pm = Box::new(Self {
            lit: [[7 * PRICE_SCALE as u16; 256]; 64],
            ctx_map: [0; 256],
            o2_ctx_map: Box::new([0; 1024]),
            tok_dp: [[[[5 * PRICE_SCALE as u16; 12]; 5]; 4]; 8],
            short_rep_dp: [[5 * PRICE_SCALE as u16; 4]; 8],
            tok_ctx_mode: 0,
            tok_prev_map: [0; 256],
            off_slot: [[0; 64]; 4],
            align4: [4 * PRICE_SCALE as u16; 16],
            extra_ll: [0; 48],
            extra_ml: [0; 48],
            extra_ml_lut: [0; 36],
            extra_ll_inc: [0; 36],
            lit_mode: 0,
            pos_sub_mask: 3,
            pos_sub_sh: 2,
            pos_sub_prev_sh: 6,
            use_align4: align4_en,
        });
        pm.reset_default(align4_en);
        pm
    }

    #[inline(always)]
    pub fn tok_ctx(&self, src: &[u8], seq_start: usize) -> usize {
        match self.tok_ctx_mode {
            0 => 0,
            1 => seq_start & 3,
            _ => {
                let prev = if seq_start > 0 {
                    // SAFETY: `seq_start <= src.len()`, so `seq_start - 1 < src.len()`.
                    unsafe { *src.get_unchecked(seq_start - 1) }
                } else {
                    0
                };
                // SAFETY: `prev` is `u8`, `tok_prev_map` entries are `< 8`.
                unsafe { *self.tok_prev_map.get_unchecked(prev as usize) as usize }
            }
        }
    }

    #[inline]
    pub fn set_tok_row(&mut self, ctx: usize, raw: &[u16; 244]) {
        for llc in 0..4 {
            for ot in 0..5 {
                for mlc in 0..12 {
                    self.tok_dp[ctx][llc][ot][mlc] = raw[ot * 48 + mlc * 4 + llc];
                }
            }
            self.short_rep_dp[ctx][llc] = raw[240 + llc];
        }
    }

    pub fn reset_default(&mut self, align4_en: bool) {
        let s = PRICE_SCALE as u16;
        for row in &mut self.lit {
            row.fill(7 * s);
        }
        self.align4.fill(4 * s);
        self.lit_mode = 0;
        self.pos_sub_mask = 3;
        self.pos_sub_sh = 2;
        self.pos_sub_prev_sh = 6;
        self.use_align4 = align4_en;
        for (i, m) in self.ctx_map.iter_mut().enumerate() {
            *m = (i >> 2) as u8;
        }
        self.o2_ctx_map.fill(0);
        for (i, (ll, ml)) in self.extra_ll.iter_mut().zip(self.extra_ml.iter_mut()).enumerate() {
            let v = if i < 8 { ((2 + i / 2) as u16) * s } else { 6 * s };
            *ll = v;
            *ml = v;
        }
        let mut raw = [5 * s; 244];
        for (t, slot) in raw[..240].iter_mut().enumerate() {
            let ot = t / 48;
            let rem = t - ot * 48;
            let mlc = rem >> 2;
            let llc = rem & 3;
            let base = if ot == 4 { 5 } else if ot == 0 { 4 } else { 6 };
            *slot = ((base + if mlc > 4 { 2 } else { 0 } + if llc == 3 { 1 } else { 0 }) as u16) * s;
        }
        self.tok_ctx_mode = 0;
        self.tok_prev_map.fill(0);
        self.set_tok_row(0, &raw);
        let dp0 = self.tok_dp[0];
        let sr0 = self.short_rep_dp[0];
        for c in 1..8 {
            self.tok_dp[c] = dp0;
            self.short_rep_dp[c] = sr0;
        }
        for row in &mut self.off_slot {
            for (sl, slot) in row.iter_mut().enumerate() {
                *slot = ((4 + sl / 16) as u16) * s;
            }
        }
        self.rebuild_luts();
    }

    pub fn rebuild_luts(&mut self) {
        for ml in 0..36u32 {
            let c = if ml < 13 {
                0
            } else {
                let (s, _, eb) = len_to_slot(ml - 13);
                self.extra_ml[s as usize] as u32 + (eb as u32) * PRICE_SCALE
            };
            self.extra_ml_lut[ml as usize] = c.min(u16::MAX as u32) as u16;
        }
        for lr in 0..36u32 {
            // Signed differences telescope even when the next slot is cheaper.
            self.extra_ll_inc[lr as usize] =
                self.extra_ll_cost(lr + 1) as i16 - self.extra_ll_cost(lr) as i16;
        }
    }

    #[inline(always)]
    pub fn freq_to_cost(count: u32, total: u32, nsym: u32) -> u16 {
        if total == 0 {
            return (8 * PRICE_SCALE) as u16;
        }
        let alpha = if nsym <= 64 { 0.5 * (nsym as f64) } else { 32.0 };
        let p = (count as f64 + 0.5) / (total as f64 + alpha);
        let c = (-p.log2() * (PRICE_SCALE as f64)).round() as i32;
        c.clamp(4, (16 * PRICE_SCALE) as i32) as u16
    }

    /// Literal price at `src[pos]`. Only `src[pos]` is bounds-checked (one predictable compare):
    /// `pos - rep0` / `pos - 1` are then `< pos`, byte-valued indices hit 256-entry rows, and the
    /// context maps are masked to their row counts (`build_prev_ctx_map` values are already
    /// `<= 63` / `<= 31`, so the masks never change a price).
    #[inline(always)]
    pub fn lit_cost_mode<const LIT_MODE: u8>(&self, src: &[u8], pos: usize, rep0: u32) -> u32 {
        let c = src[pos] as usize;
        if LIT_MODE == 0 {
            return self.lit[0][c] as u32;
        }
        let ref_b = if pos >= rep0 as usize {
            src[pos - rep0 as usize]
        } else {
            0
        };
        if LIT_MODE == 1 {
            return self.lit[0][(c as u8).wrapping_sub(ref_b) as usize] as u32;
        }
        let prev = if pos > 0 { src[pos - 1] as usize } else { 0 };
        if LIT_MODE == 2 {
            let ctx = (self.ctx_map[prev] & 63) as usize;
            return self.lit[ctx][c] as u32;
        }
        if LIT_MODE == 3 {
            let ctx = (self.ctx_map[prev] & 31) as usize;
            let d = (c as u8).wrapping_sub(ref_b) as usize;
            return self.lit[ctx][d] as u32;
        }
        if LIT_MODE == 4 {
            let ctx = (((pos & self.pos_sub_mask as usize) << self.pos_sub_sh)
                | (prev >> self.pos_sub_prev_sh))
                & 63;
            let d = (c as u8).wrapping_sub(ref_b) as usize;
            return self.lit[ctx][d] as u32;
        }
        if LIT_MODE == 6 {
            let prev2 = if pos > 1 { src[pos - 2] as usize } else { 0 };
            let st = ((PREV2_CLS4[prev2] as usize) << 8) | prev;
            let ctx = (self.o2_ctx_map[st] & 63) as usize;
            return self.lit[ctx][c] as u32;
        }
        let ctx = ((pos & 3) << 3) | (prev >> 5);
        self.lit[ctx][c] as u32
    }

    #[inline(always)]
    pub fn offset_slot_tail(&self, off: u32) -> (usize, u32) {
        let d = off - 1;
        if d < 4 {
            return (d as usize, 0);
        }
        let lg = 31 - d.leading_zeros();
        let slot = ((lg << 1) + ((d >> (lg - 1)) & 1)) as usize;
        let eb = lg - 1;
        let tail = if self.use_align4 && eb >= 4 {
            (eb - 4) * PRICE_SCALE + self.align4[(d & 15) as usize] as u32
        } else {
            eb * PRICE_SCALE
        };
        (slot, tail)
    }

    #[inline(always)]
    pub fn extra_ml_cost(&self, ml: u32) -> u32 {
        if ml < 13 {
            return 0;
        }
        // `ml < 36` and `len_to_slot` slots `<= 47` keep these lookups bounds-check free.
        if ml < 36 {
            return self.extra_ml_lut[ml as usize] as u32;
        }
        let (s, _, eb) = len_to_slot(ml - 13);
        self.extra_ml[s as usize] as u32 + (eb as u32) * PRICE_SCALE
    }

    #[inline(always)]
    pub fn extra_ll_cost(&self, ll: u32) -> u32 {
        if ll < 3 {
            return 0;
        }
        let (s, _, eb) = len_to_slot(ll - 3);
        self.extra_ll[s as usize] as u32 + (eb as u32) * PRICE_SCALE
    }
}

/// Prices live separately so failed relaxations only touch four bytes.
/// After any match rep[0] is its distance, including both halves of
/// a match + literal + rep0 edge.
#[derive(Clone, Copy, Default)]
pub struct OptNode {
    pub rep: [u32; 4],
    pub ml: u32,
    // Literal run if ml == 0. Otherwise the first match's length (zero
    // for a simple edge) and offset type (0..=4). Blocks are <= 2 MiB, so
    // both fit in the low 29 bits; the top three hold the parent state slot.
    detail: u32,
}

impl OptNode {
    /// Most DP states a position can hold: the parent slot takes three bits.
    pub(super) const MAX_SLOTS: usize = 8;
    const PARENT_SHIFT: u32 = 29;
    const DETAIL_MASK: u32 = (1 << Self::PARENT_SHIFT) - 1;

    /// A literal run of `run` bytes that started from state slot `parent` at
    /// its first byte's position.
    #[inline(always)]
    pub(super) fn literal(rep: [u32; 4], run: u32, parent: usize) -> Self {
        debug_assert!(run <= 1 << 21 && parent < Self::MAX_SLOTS);
        Self { rep, ml: 0, detail: run | ((parent as u32) << Self::PARENT_SHIFT) }
    }

    /// A match edge taken from state slot `parent` at its start position.
    #[inline(always)]
    pub(super) fn matched(rep: [u32; 4], ml: u32, pre_ml: u32, otype: u8, parent: usize) -> Self {
        debug_assert!(ml > 0 && pre_ml <= 1 << 21 && otype <= 4 && parent < Self::MAX_SLOTS);
        Self {
            rep,
            ml,
            detail: (pre_ml << 3) | u32::from(otype) | ((parent as u32) << Self::PARENT_SHIFT),
        }
    }

    #[inline(always)]
    pub(super) fn lit_run(self) -> u32 {
        if self.ml == 0 { self.detail & Self::DETAIL_MASK } else { 0 }
    }

    pub(super) fn match_detail(self) -> (u32, u8) {
        debug_assert_ne!(self.ml, 0);
        ((self.detail & Self::DETAIL_MASK) >> 3, (self.detail & 7) as u8)
    }

    /// State slot this edge leaves from: the match's start position, or the
    /// first byte of the literal run.
    #[inline(always)]
    pub(super) fn parent(self) -> usize {
        (self.detail >> Self::PARENT_SHIFT) as usize
    }
}

const _: () = assert!(core::mem::size_of::<OptNode>() == 24);

#[cfg(test)]
mod tests {
    use super::probe::Mode;
    use super::*;

    #[test]
    fn table_bytes_is_what_init_allocates() {
        let lens = [
            1usize,
            1000,
            (1 << 18) + 1,
            (1 << 22) - 1,
            1 << 22,
            (1 << 22) + 6,
            5 << 20,
            (5 << 20) + 1,
            1 << 23,
            (1 << 23) + 1,
            9 << 20,
        ];
        for max_win in [1u32 << 23, 1 << 24, 1 << 26] {
            for ldm in [false, true] {
                for len in lens {
                    assert_allocates_table_bytes(len, max_win, ldm);
                }
            }
        }
    }

    fn allocated_bytes(mf: &BTMatchFinder) -> usize {
        let words = mf.h2.capacity()
            + mf.h3.capacity()
            + mf.h4.capacity()
            + mf.son.capacity()
            + mf.tiers.iter().map(|t| t.tab.capacity()).sum::<usize>();
        words * 4
    }

    fn assert_allocates_table_bytes(len: usize, max_win: u32, ldm: bool) {
        for full_dense in [false, true] {
            let mut mf = BTMatchFinder::new();
            mf.init_with(len, max_win, 8, ldm, full_dense);
            assert_eq!(
                BTMatchFinder::table_bytes_with(len, max_win, ldm, full_dense),
                allocated_bytes(&mf),
                "{len} bytes, window {max_win}, ldm {ldm}, full_dense {full_dense}"
            );
        }
    }

    /// Window and reach of every optimal-parser level (`opt_params` in `cl/mod.rs`).
    const LEVELS: [(u32, bool); 5] =
        [(1 << 23, false), (1 << 24, false), (1 << 25, false), (1 << 26, false), (1 << 26, true)];

    #[test]
    fn table_bytes_is_exact_for_every_level_and_segment_size() {
        for len in [64 << 10, 4 << 20, (4 << 20) + (128 << 10), 16 << 20, (16 << 20) + 327_680, 64 << 20] {
            for (max_win, ldm) in LEVELS {
                assert_allocates_table_bytes(len, max_win, ldm);
            }
        }
        // A finder reused for a smaller chunk keeps its larger tables: `table_bytes` bounds
        // a fresh finder, and the coder makes one per segment.
        let mut mf = BTMatchFinder::new();
        mf.init(16 << 20, 1 << 24, 8, false);
        mf.init(64 << 10, 1 << 24, 8, false);
        assert!(allocated_bytes(&mf) >= BTMatchFinder::table_bytes(64 << 10, 1 << 24, false));
    }

    #[test]
    fn segments_up_to_twice_the_dense_window_keep_their_whole_tree() {
        // Default 4 MiB segments (and their transform margin) are coded as before: one
        // tree over the whole reach of the level, no tier.
        for len in [64 << 10, 4 << 20, (4 << 20) + (128 << 10), 8 << 20] {
            for (max_win, ldm) in LEVELS {
                let g = BTMatchFinder::geometry(len, max_win, ldm);
                let (win, h4_bits, tree) = BTMatchFinder::dense(len, max_win);
                assert_eq!((g.win, g.h4_bits, g.tree, g.reach), (win, h4_bits, tree, 0));
                assert_eq!(g.tiers, [TierGeom::default(); 2]);
            }
        }
    }

    #[test]
    fn a_long_segment_keeps_a_dense_tree_and_reaches_its_window_with_the_tiers() {
        let mib = |b: usize| b as f64 / (1 << 20) as f64;
        for len in [16usize << 20, (16 << 20) + 327_680, 64 << 20, (64 << 20) + 1_114_112] {
            for (max_win, ldm) in LEVELS {
                let g = BTMatchFinder::geometry(len, max_win, ldm);
                let dense_cap = if ldm { HIER_DENSE_L9 } else { HIER_DENSE };
                let mid_span = if ldm { MID_SPAN_L9 } else { MID_SPAN };
                if ldm && len <= dense_cap as usize {
                    let (win, h4_bits, tree) = BTMatchFinder::dense(len, max_win);
                    assert_eq!((g.win, g.h4_bits, g.tree, g.reach), (win, h4_bits, tree, 0));
                    assert_eq!(g.tiers, [TierGeom::default(); 2]);
                    continue;
                }
                assert_eq!((g.win, g.tree), (dense_cap, dense_cap as usize), "{len} {max_win}");
                let reach = if ldm { MAX_DIST } else { max_win as usize }.min(len - 1);
                assert_eq!(g.reach, reach);
                // The mid tier starts where the tree stops; the far tier where it stops.
                let [mid, far] = g.tiers;
                assert_eq!(mid.delay + mid.lookahead(), dense_cap as usize);
                assert!(mid.buckets > 0);
                if reach > dense_cap as usize - 1 + mid_span {
                    assert_eq!(far.delay + far.lookahead(), dense_cap as usize + mid_span);
                    assert!(far.buckets > 0);
                } else {
                    assert_eq!(far, TierGeom::default());
                }
                if len > dense_cap as usize * 2 {
                    let old = BTMatchFinder::dense(len, max_win);
                    let old_bytes = ((1usize << 16) + (4 << 17) + (1 << old.1) + 2 * old.2) * 4;
                    let new_bytes = BTMatchFinder::table_bytes(len, max_win, ldm);
                    assert!(new_bytes < old_bytes, "{len} {max_win}: {} vs {}", mib(new_bytes), mib(old_bytes));
                }
            }
        }
    }

    #[test]
    fn dense_level_nine_stops_at_the_distance_limit() {
        for n in [16 << 20, 64 << 20, MAX_DIST, MAX_DIST + 1, 256 << 20] {
            let g = BTMatchFinder::geometry_with(n, MAX_DIST as u32, true, true);
            assert_eq!(g.tree, n.min(MAX_DIST));
            assert_eq!(g.reach, 0);
            assert_eq!(g.tiers, [TierGeom::default(); 2]);
            assert!(g.win as usize <= MAX_DIST);
        }
    }

    #[test]
    fn h4_table_follows_the_positions_it_holds() {
        let bits = |len, max_win| BTMatchFinder::geometry(len, max_win, false).h4_bits;
        // A window in full use keeps its table.
        assert_eq!(bits(1 << 22, 1 << 23), 20);
        assert_eq!(bits(1 << 23, 1 << 23), 22);
        // A long chunk keeps a dense window of 4 MiB in full use.
        assert_eq!(bits(64 << 20, 1 << 23), 20);
        assert_eq!(bits(64 << 20, 1 << 26), 20);
        assert_eq!(bits(10 << 20, 1 << 24), 20);
        // With `full_dense`, levels 6 and 7 keep their whole window, level 8 does not.
        let full = |len, max_win| BTMatchFinder::geometry_with(len, max_win, false, true);
        assert_eq!(full(64 << 20, 1 << 23).h4_bits, 22);
        assert_eq!(full(64 << 20, 1 << 25).h4_bits, 23);
        assert_eq!(full(10 << 20, 1 << 24).h4_bits, 21);
        assert_eq!(full(64 << 20, 1 << 26), BTMatchFinder::geometry(64 << 20, 1 << 26, false));
        // A chunk shorter than its window: under five positions per bucket.
        assert_eq!(bits((1 << 22) + 6, 1 << 23), 20);
        assert_eq!(bits(5 << 20, 1 << 23), 20);
        assert_eq!(bits((5 << 20) + 1, 1 << 23), 21);
        assert_eq!(bits(8 << 20, 1 << 24), 22);
        assert_eq!(bits((8 << 20) - 1, 1 << 26), 21);
    }

    /// Random bytes where each `(from, to)` copies `phrase_len` bytes at `from` to `to`: only
    /// the tiers can find a copy farther than the dense window.
    fn far_copies(len: usize, phrase_len: usize, copies: &[(usize, usize)]) -> Vec<u8> {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut src: Vec<u8> = (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 32) as u8
            })
            .collect();
        for &(from, to) in copies {
            src.copy_within(from..from + phrase_len, to);
        }
        src
    }

    #[test]
    fn the_tiers_find_copies_far_past_the_dense_window() {
        // One phrase copied 18 MiB later (L9 mid tier), another 36 MiB later (L9 far tier), each
        // at an offset that is no multiple of either sampling step: the lookahead must
        // still report them from their first byte. Also test L8's 4 MiB dense window at 6 & 20 MiB.
        for (max_win, ldm, d_mid, d_far, dense_cap, tail) in [
            (1u32 << 26, false, 6usize << 20, 20usize << 20, HIER_DENSE as usize, 1usize << 20),
            (1u32 << 26, true, 18usize << 20, 34usize << 20, HIER_DENSE_L9 as usize, 4usize << 20),
        ] {
            for phrase_len in [32usize, 128] {
                let (a, mid) = (1_000_003, 1_000_003 + d_mid + 1);
                let (b, far) = (2_000_001, 2_000_001 + d_far + 7);
                let len = far + tail;
                let src = far_copies(len, phrase_len, &[(a, mid), (b, far)]);
                let mut mf = BTMatchFinder::new();
                mf.init(len, max_win, 64, ldm);
                assert!(mf.reach >= d_far && mf.tiers.iter().all(|t| t.geom.buckets > 0));
                let mut out = [Match::default(); 80];
                let mut found = Vec::new();
                // The finder may be called on a subset of the positions: the tiers insert the
                // positions it skipped.
                let probes = (0..len).step_by(4093).chain(mid - 64..mid + 64).chain(far - 64..far + 64);
                let mut probes: Vec<usize> = probes.collect();
                probes.sort_unstable();
                probes.dedup();
                for pos in probes {
                    let nm = mf.find_matches(&src, pos, len, len, 273, &mut out);
                    for m in &out[..nm] {
                        let (d, l) = (m.dist as usize, m.len as usize);
                        assert!(d >= 1 && d <= pos && d <= MAX_DIST && pos + l <= len);
                        assert_eq!(src[pos - d..pos - d + l], src[pos..pos + l], "position {pos}");
                        if d > dense_cap {
                            found.push((pos, d, l));
                        }
                    }
                }
                let has = |at, d| found.iter().any(|&(p, fd, l)| p == at && fd == d && l >= phrase_len);
                assert!(has(mid, mid - a), "{ldm} {phrase_len}: {found:?}");
                assert!(has(far, far - b), "{ldm} {phrase_len}: {found:?}");
                // The far tier holds a sampled position of the far phrase.
                let pos_mask = !mf.tag_mask();
                assert!(mf.tiers[1].tab.iter().any(|&s| (s & pos_mask) as usize > b
                    && ((s & pos_mask) as usize) <= b + phrase_len));
            }
        }
    }

    #[test]
    fn the_tiers_stay_within_the_reach_of_the_level() {
        // Level 6 reaches 16 MiB: a copy 20 MiB back is not returned.
        let first = 4096;
        let far = first + (20 << 20);
        let len = far + 4096;
        let src = far_copies(len, 128, &[(first, far)]);
        let mut mf = BTMatchFinder::new();
        mf.init(len, 1 << 24, 48, false);
        assert_eq!(mf.reach, 1 << 24);
        let mut out = [Match::default(); 64];
        for pos in (0..len).step_by(65_521).chain(far - 32..far + 32) {
            let nm = mf.find_matches(&src, pos, len, len, 96, &mut out);
            assert!(out[..nm].iter().all(|m| m.dist as usize <= 1 << 24), "position {pos}");
        }
    }

    #[test]
    fn a_chunk_shorter_than_its_window_keeps_a_tree_of_its_own_length() {
        // Every position is inserted, the last ones included: the tree holds them all,
        // and each match points at equal bytes.
        let n = (1 << 18) + 4321;
        let src: Vec<u8> = (0..n).map(|i| (i * 7 % 13 + i / 4096) as u8).collect();
        let mut mf = BTMatchFinder::new();
        mf.init(n, 1 << 23, 16, false);
        assert_eq!(mf.son.len(), 2 * n);
        let mut out = [Match::default(); 32];
        let mut found = 0;
        for pos in 0..n {
            let nm = mf.find_matches(&src, pos, n, n, 64, &mut out);
            found += nm;
            for m in &out[..nm] {
                let (d, l) = (m.dist as usize, m.len as usize);
                assert!(d >= 1 && d <= pos && pos + l <= n, "position {pos}: {d}, {l}");
                assert_eq!(src[pos - d..pos - d + l], src[pos..pos + l], "position {pos}");
            }
        }
        assert!(found > n / 2);
    }

    #[test]
    #[should_panic(expected = "inconsistent table sizes")]
    fn a_position_past_the_chunk_is_refused() {
        let src = vec![7u8; 400];
        let mut mf = BTMatchFinder::new();
        mf.init(100, 1 << 23, 16, false);
        mf.find_matches(&src, 150, 400, 400, 64, &mut [Match::default(); 32]);
    }

    /// What the tests of `BlockSearch`, here and in `opt_block`, need of a finder.
    impl BTMatchFinder {
        /// Tables that soon wrap, clash and sample: `2^win_bits` positions, `2^h4_bits` trees
        /// and, with `tiers`, a mid tier from there to 4 windows back and a far one to 16.
        pub(in crate::cl) fn init_small(
            &mut self,
            chunk_len: usize,
            win_bits: u32,
            h4_bits: u32,
            depth: u32,
            tiers: bool,
        ) {
            let win = 1usize << win_bits;
            let tier = |lo: usize, hi: usize, step: usize| TierGeom {
                buckets: (hi - lo).div_ceil(step * TIER_WAYS),
                step,
                delay: lo - (step - 1),
            };
            let (reach, tiers) = if tiers {
                (16 * win, [tier(win, 4 * win, MID_STEP_L9), tier(4 * win, 16 * win, FAR_STEP)])
            } else {
                (0, [TierGeom::default(); 2])
            };
            let g = Geometry { win: win as u32, h4_bits, tree: chunk_len.clamp(1, win), reach, tiers };
            self.set_geometry(g, chunk_len, depth);
        }

        /// Gives the slots no position took yet a content that `tables` can compare.
        pub(in crate::cl) fn zero_tree(&mut self) {
            self.son.fill(MaybeUninit::new(0));
        }

        /// All that later positions read (once `zero_tree` followed the `init`).
        pub(in crate::cl) fn tables(&self) -> Vec<u32> {
            let mut all = vec![self.last_pos.map_or(0, |p| p as u32 + 1)];
            for t in &self.tiers {
                all.extend([t.next_insert as u32, t.next_lookup as u32]);
                all.extend_from_slice(&t.tab);
            }
            all.extend_from_slice(&self.dist_cache);
            for table in [&self.h2, &self.h3, &self.h4] {
                all.extend_from_slice(table);
            }
            // SAFETY: `zero_tree` wrote every slot, and `MaybeUninit<u32>` is laid out as `u32`.
            all.extend_from_slice(unsafe {
                core::slice::from_raw_parts(self.son.as_ptr().cast::<u32>(), self.son.len())
            });
            all
        }

        /// The reference for `tier_matches`: each key is hashed when it is looked up, and each
        /// distance of the cache checked at every position.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn plain_tier_matches(
            &mut self,
            src: &[u8],
            pos: usize,
            chunk_limit: usize,
            blk_avail: usize,
            max_dist: usize,
            mut best_len: u32,
            out: &mut [Match],
            mut nmatch: usize,
        ) -> usize {
            self.tier_insert(src, pos);
            let tag_mask = self.tag_mask();
            let pos_mask = !tag_mask;
            let pos_bits = self.pos_bits;
            let floor = (self.win_size - 1) as usize;
            let reach = self.reach;
            let Some(key_end) = chunk_limit.checked_sub(TIER_READ) else { return nmatch };
            for t in self.tiers.iter_mut().rev() {
                let g = t.geom;
                if g.buckets == 0 {
                    continue;
                }
                let end = (pos + g.lookahead()).min(key_end);
                let mut q = t.next_lookup.max(pos);
                while q <= end {
                    let (b, tag) = Self::tier_key(src, q, g.buckets);
                    let want = tag.checked_shl(pos_bits).unwrap_or(0) & tag_mask;
                    for &slot in t.tab[b..b + TIER_WAYS].iter().rev() {
                        let p1 = (slot & pos_mask) as usize;
                        if p1 == 0 || slot & tag_mask != want {
                            continue;
                        }
                        let d = q - (p1 - 1);
                        if d > floor && d <= reach && src[p1 - 1..][..TIER_KEY] == src[q..][..TIER_KEY] {
                            let cache = &mut self.dist_cache;
                            let at = cache.iter().position(|&c| c == d as u32).unwrap_or(DIST_CACHE - 1);
                            cache.copy_within(0..at, 1);
                            cache[0] = d as u32;
                        }
                    }
                    q += 1;
                }
                t.next_lookup = t.next_lookup.max(q);
            }
            if blk_avail < TIER_KEY {
                return nmatch;
            }
            let cur = &src[pos..pos + blk_avail];
            let mut added = 0;
            for &d in &self.dist_cache {
                let d = d as usize;
                if added == TIER_MAX_OUT || d == 0 || d <= max_dist || d > pos {
                    continue;
                }
                let len = common_prefix(&src[pos - d..pos - d + blk_avail], cur);
                if len >= TIER_KEY && len as u32 > best_len {
                    while nmatch > 0 && out[nmatch - 1].dist as usize >= d {
                        nmatch -= 1;
                    }
                    out[nmatch] = Match { len: len as u32, dist: d as u32 };
                    nmatch += 1;
                    best_len = len as u32;
                    added += 1;
                }
            }
            nmatch
        }
    }

    #[test]
    fn a_search_dropped_anywhere_leaves_the_positions_it_returned_and_no_other() {
        // Four letters and 64 trees: walks clash. The copies make matches of all lengths around
        // `nice_len`, past which the walks are undone before the drop undoes the rest.
        let n = 700;
        let mut src: Vec<u8> = far_copies(n, 0, &[]).iter().map(|b| b'a' + (b >> 6)).collect();
        for at in (97..n - 80).step_by(97) {
            src.copy_within(at - 97..at - 97 + 40 + at % 41, at);
        }
        let mut tmp = [Match::default(); 40];
        let finder = || {
            let mut mf = BTMatchFinder::new();
            mf.init_small(n, 8, 6, 24, true);
            mf.zero_tree();
            mf
        };
        for cut in (0..n).step_by(3) {
            let (mut overlapped, mut plain) = (finder(), finder());
            probe::with(Mode::Overlapped, || {
                let mut search = overlapped.search_block(&src, 0, n, n, 40, 64, &mut tmp);
                for pos in 0..cut {
                    search.matches_at(pos);
                }
            });
            for pos in 0..cut {
                plain.find_matches(&src, pos, n, n, 40, &mut tmp);
            }
            assert!(overlapped.tables() == plain.tables(), "dropped at {cut}");
        }
        let counts = probe::take(Mode::Overlapped);
        assert!(counts.clashes > 0 && counts.edges > 0 && counts.most_undone > 16, "{counts:?}");
    }

    #[test]
    fn each_chunk_starts_without_overlap() {
        // Four letters in 8 trees, whose walks soon visit enough nodes to overlap.
        let src: Vec<u8> = far_copies(5000, 0, &[]).iter().map(|b| b'a' + (b >> 6)).collect();
        let mut tmp = [Match::default(); 300];
        let mut mf = BTMatchFinder::new();
        for (n, depth) in [(SPAN - 1, 200), (5000, 100), (SPAN - 1, 200), (5000, 200)] {
            mf.init_small(n, 13, 3, depth, false);
            let mut search = mf.search_block(&src, 0, n, n, 64, 64, &mut tmp);
            for pos in 0..n {
                search.matches_at(pos);
            }
            drop(search);
            let alone = probe::take(Mode::ByRule).alone;
            if n < SPAN {
                assert_eq!(alone, n);
            } else {
                assert!((SPAN..SPAN + 200).contains(&alone) && !mf.paused, "{alone} searched alone");
            }
        }
        // Small chunks need no room for walks in flight.
        let mut mf = BTMatchFinder::new();
        mf.init_small(SPAN - 1, 13, 3, 200, false);
        mf.search_block(&src, 0, SPAN - 1, SPAN - 1, 64, 64, &mut tmp).matches_at(0);
        assert!(mf.walk_found.is_empty() && mf.walk_log.is_empty());
    }

    #[test]
    fn overlap_pays_at_nodes_no_walk_loaded_before() {
        // Per 100 positions counted in chunks of the corpus: fresh nodes, nodes of walks that
        // advanced alone, and times walks were undone; and whether overlapped walks took less time.
        for (chunk, tree, fresh, lone, undone, pays) in [
            ("a text", 1_830_000, 215, 1, 0, true),
            ("a star catalogue", 4_194_000, 286, 2, 0, true),
            ("a database", 4_194_000, 170, 9, 0, true),
            ("molecules", 4_194_000, 296, 25, 4, true),
            ("a web log", 2_920_000, 70, 4, 0, true),
            ("a log in JSON", 1_227_000, 48, 20, 0, false),
            ("a system log", 990_000, 86, 46, 1, false),
            ("a document", 653_000, 63, 89, 0, false),
            ("a PDF file", 820_000, 38, 3, 0, false),
            ("the end of a program", 146_000, 95, 182, 0, false),
            ("schemas, with the depth of level 9", 2_412_000, 301, 2015, 0, false),
        ] {
            let stalls = lone * COST_LONE + undone * COST_UNDONE;
            assert_eq!(overlap_pays(tree, 100, fresh, stalls), pays, "{chunk}");
        }
    }

    #[test]
    #[should_panic(expected = "inconsistent table sizes")]
    fn a_block_past_the_chunk_is_refused() {
        let src = vec![7u8; 400];
        let mut mf = BTMatchFinder::new();
        mf.init(100, 1 << 23, 16, false);
        mf.search_block(&src, 0, 101, 400, 64, 64, &mut [Match::default(); 32]);
    }

    #[test]
    #[should_panic(expected = "past its block")]
    fn a_position_past_the_block_is_refused() {
        let src = vec![7u8; 400];
        let mut mf = BTMatchFinder::new();
        mf.init(400, 1 << 23, 16, false);
        mf.search_block(&src, 0, 100, 400, 64, 64, &mut [Match::default(); 32]).matches_at(100);
    }

    #[test]
    #[should_panic(expected = "no room for the matches of a position")]
    fn a_short_match_buffer_is_refused() {
        let src = vec![7u8; 400];
        let mut mf = BTMatchFinder::new();
        mf.init(400, 1 << 23, 16, false);
        mf.search_block(&src, 0, 400, 400, 64, 64, &mut [Match::default(); 22]);
    }

    #[test]
    fn walks_that_wait_and_walks_undone_count_as_stalls() {
        // Letters, in two trees or in many, then a run of one letter to skip.
        let mut src: Vec<u8> = far_copies(900, 0, &[]).iter().map(|b| b'a' + b % 20).collect();
        src[600..].fill(b'a');
        let mut tmp = [Match::default(); 300];
        let waits = [1, 16].map(|h4_bits| {
            let mut mf = BTMatchFinder::new();
            mf.init_small(900, 13, h4_bits, 200, false);
            probe::with(Mode::Overlapped, || {
                let mut search = mf.search_block(&src, 0, 900, 900, 64, 64, &mut tmp);
                for pos in 0..=600 {
                    search.matches_at(pos);
                }
                let waits = search.stalls;
                // A pause that begins meanwhile goes on past the run.
                search.mf.paused = true;
                assert!(search.matches_at(601).last().unwrap().len >= 64);
                assert!((COST_UNDONE..2 * COST_UNDONE).contains(&(search.stalls - waits)));
                assert!(search.alone);
                waits
            })
        });
        assert!(waits[0] > 600 * COST_LONE && waits[1] < 600, "{waits:?}");
    }

    #[test]
    fn stalls_count_for_a_while_where_walks_do_not_overlap() {
        let src = vec![7u8; 5000];
        let mut tmp = [Match::default(); 32];
        let mut mf = BTMatchFinder::new();
        mf.init_small(5000, 13, 3, 16, false);
        let mut search = mf.search_block(&src, 0, 5000, 5000, 64, 64, &mut tmp);
        search.stalls = 1 << 20;
        // What the walks save in a span makes up for a fourth of that.
        for (paused, stalls) in [(true, 1 << 19), (true, 1 << 18), (false, 0)] {
            (search.counted, search.fresh) = (SPAN, 20 * SPAN);
            search.end_span();
            assert_eq!((search.mf.paused, search.stalls), (paused, stalls));
            assert_eq!((search.counted, search.fresh), (0, 0));
        }
    }

    #[test]
    #[should_panic(expected = "positions must be increasing")]
    fn a_search_does_not_go_back() {
        let src = vec![7u8; 4096];
        let mut mf = BTMatchFinder::new();
        mf.init(src.len(), 1 << 23, 16, false);
        let mut tmp = [Match::default(); 32];
        let mut search = mf.search_block(&src, 0, 4096, 4096, 64, 64, &mut tmp);
        search.matches_at(100);
        search.matches_at(99);
    }

    #[test]
    fn wide_comparisons_agree_with_byte_by_byte_ones() {
        // Two strings that first differ at `at`, compared from every offset up to there.
        const MAX: usize = 70;
        let a: Vec<u8> = (0..MAX + COMPARE_PAST).map(|i| (i * 37 % 251) as u8).collect();
        for at in 0..a.len() {
            let mut b = a.clone();
            b[at] ^= 1;
            for len in 0..=at.min(MAX + 7) {
                // SAFETY: both strings hold `MAX + 40` bytes.
                let found = unsafe { equal_from(a.as_ptr(), b.as_ptr(), len, MAX) };
                if at < MAX {
                    assert_eq!(found, at, "from {len}");
                } else {
                    assert!((MAX..MAX + COMPARE_PAST).contains(&found), "{at} from {len}: {found}");
                }
            }
        }
        // Equality masks, at distances below and above their span.
        let src: Vec<u8> = far_copies(300, 0, &[]).iter().map(|b| b % 3).collect();
        for at in [40, 200, src.len() - EQUAL_SPAN] {
            for d in 1..=at {
                let mask = BTMatchFinder::equal_mask(&src, at, d);
                for i in 0..EQUAL_SPAN {
                    assert_eq!(mask >> i & 1 == 1, src[at + i] == src[at + i - d], "{at} {d} {i}");
                }
            }
        }
    }
}
