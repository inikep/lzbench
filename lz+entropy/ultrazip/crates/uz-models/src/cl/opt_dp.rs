//! Forward DP of the optimal parser: state relaxation, DP passes and windows, backtracking.
//!
//! Forward optimal LZ DP lineage: Igor Pavlov (LZMA), Charles Bloom, Zopfli, and Zstandard.

use super::*;

/// Price of a DP state nothing reached yet.
const DP_INF: u32 = 0xE000_0000;

/// Fewest lengths of one match worth offering eight at a time (`relax_lens`).
const WIDE_RELAX_MIN: u32 = 5;

/// Exact speed-ups of the optimal parser: each gives the same parse for less time.
/// Production uses [`ParseTune::DEFAULT`]; tests switch them per thread (`PARSE_TUNE`) to
/// check that, and to time them on real files.
#[derive(Clone, Copy, Debug)]
pub(super) struct ParseTune {
    /// Offer a match's lengths eight at a time (`relax_lens`).
    pub(super) vec_relax: bool,
    /// Skip a secondary state's repeat match the cheapest state already offered for no
    /// more (several states per position).
    pub(super) skip_sec_reps: bool,
}

impl ParseTune {
    pub(super) const DEFAULT: Self = Self { vec_relax: true, skip_sec_reps: true };
}

#[cfg(test)]
thread_local! {
    pub(super) static PARSE_TUNE: core::cell::Cell<ParseTune> = const { core::cell::Cell::new(ParseTune::DEFAULT) };
    /// Switches one more exact speed-up like those of `PARSE_TUNE`: the key rows of
    /// `DpNodes` (two or four states per position).
    pub(super) static KEY_ROWS: core::cell::Cell<bool> = const { core::cell::Cell::new(true) };
    /// And one more: the vector form of `adv_within` (several states per position).
    pub(super) static VEC_ADV: core::cell::Cell<bool> = const { core::cell::Cell::new(true) };
    /// Passes run with key rows in the unused nodes, and in memory of their own.
    static KEY_ROW_PASSES: core::cell::Cell<[u64; 2]> = const { core::cell::Cell::new([0; 2]) };
    /// Search effort a profile run tries in place of the level's (`prof_encode_file`): DP
    /// passes, finder depth, nice length. Zero keeps the level's value.
    pub(super) static OPT_TWEAK: core::cell::Cell<(usize, u32, u32)> = const { core::cell::Cell::new((0, 0, 0)) };
}

#[inline(always)]
fn parse_tune() -> ParseTune {
    #[cfg(test)]
    {
        PARSE_TUNE.get()
    }
    #[cfg(not(test))]
    {
        ParseTune::DEFAULT
    }
}

#[inline(always)]
fn key_rows_on() -> bool {
    #[cfg(test)]
    {
        KEY_ROWS.get()
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// DP event counts of one pass (test profiles); nothing in other builds.
#[cfg(test)]
type DpProf = enc_prof::DpCounts;
#[cfg(not(test))]
#[derive(Default)]
struct DpProf {}

/// States the optimal parser keeps per position: the cheapest `slots` with distinct
/// first repeat distances, which price literals and the cheapest repeat match. One slot
/// is the classic single-state parse.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct DpStates {
    pub(super) slots: usize,
    /// Only the last DP pass keeps several states: earlier passes fit the prices, and a
    /// multi-state parse there steers them towards fragmented parses.
    pub(super) last_only: bool,
}

impl DpStates {
    #[cfg(test)]
    pub(super) const SINGLE: Self = Self { slots: 1, last_only: false };

    /// `UZ_DP_STATES=<slots>[,last]` (read once), which replaces every level's states. Only
    /// tests and `debug-trace` builds read it: in any other build, the archive depends on the
    /// input and the options alone.
    #[cfg(any(test, feature = "debug-trace"))]
    pub(super) fn from_env() -> Option<Self> {
        static CFG: std::sync::OnceLock<Option<DpStates>> = std::sync::OnceLock::new();
        *CFG.get_or_init(|| {
            let v = std::env::var("UZ_DP_STATES").ok()?;
            let mut parts = v.split(',').map(str::trim);
            let slots = parts.next().and_then(|n| n.parse::<usize>().ok()).unwrap_or(1);
            let rest: Vec<&str> = parts.collect();
            Some(Self {
                // Kernels exist for 1, 2, 4 and 8 states.
                slots: slots.clamp(1, OptNode::MAX_SLOTS).next_power_of_two(),
                last_only: rest.contains(&"last"),
            })
        })
    }

    #[cfg(not(any(test, feature = "debug-trace")))]
    pub(super) fn from_env() -> Option<Self> {
        None
    }
}

/// Entries of `dp_price` per position with `k` states: their prices, after, with several
/// states, the dearest one's (`DP_INF` while one is empty): comparing with it refuses most
/// offers, or finds the slot to evict.
pub(super) const fn price_stride(k: usize) -> usize {
    if k == 1 { 1 } else { k + 1 }
}

/// Index in `dp_price` of the price of state `s` at position `i`, with `k` states.
#[inline(always)]
pub(super) const fn price_idx(k: usize, i: usize, s: usize) -> usize {
    i * price_stride(k) + (price_stride(k) - k) + s
}

/// The DP nodes of one pass, `K` per position, and with two or four states per position
/// the `rep0` of every filled slot once more, as rows of `K` keys. An offer finds its slot
/// in the price row and the key row, and touches a node (24 bytes) only when it is kept.
///
/// The key rows take no memory of their own. A position has one price entry more than it
/// has nodes, so when `n` positions fit the price array of a block, `n` nodes or more of
/// the equally long node array stay unused: six words per position, for at most four keys.
struct DpNodes<'a, const K: usize> {
    nodes: &'a mut [OptNode],
    /// One word per node, or none with one or eight states (or `KEY_ROWS` off, in tests).
    /// The key of a slot nothing reached yet is arbitrary.
    keys: &'a mut [u32],
}

impl<'a, const K: usize> DpNodes<'a, K> {
    /// The nodes of `positions` positions at the start of `dp`, with key rows in the rest of
    /// it, or in `own` for a caller whose `dp` leaves too little.
    fn new(dp: &'a mut [OptNode], positions: usize, own: &'a mut Vec<u32>) -> Self {
        let (nodes, spare) = dp.split_at_mut(positions * K);
        let keys = if !matches!(K, 2 | 4) || !key_rows_on() {
            &mut []
        } else if let Some(words) = spare_words(spare, nodes.len()) {
            words
        } else {
            own.resize(nodes.len(), 0);
            &mut own[..]
        };
        Self { nodes, keys }
    }
}

/// The first `len` words of `spare` from a 16-byte boundary on, where no key row crosses a
/// cache line, or `None` if `spare` is too short for them.
fn spare_words(spare: &mut [OptNode], len: usize) -> Option<&mut [u32]> {
    const WORDS: usize = core::mem::size_of::<OptNode>() / core::mem::size_of::<u32>();
    const {
        assert!(core::mem::size_of::<OptNode>() == WORDS * core::mem::size_of::<u32>());
        assert!(core::mem::align_of::<OptNode>() >= core::mem::align_of::<u32>());
    }
    // SAFETY: an `OptNode` is six `u32` without padding (24 bytes, asserted at its
    // definition), so these are the initialized, aligned bytes of `spare` as words, and
    // whatever is written to them is a valid node again. `spare` stays borrowed for as long
    // as the words are.
    let words = unsafe {
        core::slice::from_raw_parts_mut(spare.as_mut_ptr().cast::<u32>(), spare.len() * WORDS)
    };
    let skip = words.as_ptr().align_offset(16);
    words.get_mut(skip..)?.get_mut(..len)
}

/// Price row and key row of one DP position with two or four slots: which slot an offer
/// goes to, and what filling it changes. The reference for `slot_rows_sse2`.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "sse2"))))]
mod slot_rows_scalar {
    use super::DP_INF;

    /// The slot a state of price `np` goes to: the first that is empty or holds `rep0`,
    /// else the first at the price `dearest` (the highest of `prices`). `None` when that
    /// slot is no dearer.
    #[inline(always)]
    pub(super) fn offer_slot<const K: usize>(
        prices: &[u32; K],
        keys: &[u32; K],
        dearest: u32,
        np: u32,
        rep0: u32,
    ) -> Option<usize> {
        // Most offers lose, and those no cheaper than any slot do in every case.
        if np >= dearest {
            return None;
        }
        match prices.iter().zip(keys).position(|(&p, &key)| p == DP_INF || key == rep0) {
            Some(s) => (np < prices[s]).then_some(s),
            None => prices.iter().position(|&p| p == dearest),
        }
    }

    /// Fills slot `s` with a state of price `np` and returns the row's new highest price.
    #[inline(always)]
    pub(super) fn fill_slot<const K: usize>(
        prices: &mut [u32; K],
        keys: &mut [u32; K],
        s: usize,
        np: u32,
        rep0: u32,
    ) -> u32 {
        prices[s] = np;
        keys[s] = rep0;
        prices.iter().fold(0, |max, &p| max.max(p))
    }
}

/// `slot_rows_scalar` on whole rows.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod slot_rows_sse2 {
    use super::DP_INF;
    use core::arch::x86_64::*;

    /// `LANES[s]` selects slot `s`.
    #[repr(align(64))]
    struct Lanes([[u32; 4]; 4]);
    static LANES: Lanes = Lanes([[!0, 0, 0, 0], [0, !0, 0, 0], [0, 0, !0, 0], [0, 0, 0, !0]]);

    /// A row in the low lanes, the others zero.
    #[inline(always)]
    fn load<const K: usize>(row: &[u32; K]) -> __m128i {
        // SAFETY: each arm reads the `4 * K` bytes of `row`, at any alignment.
        unsafe {
            match K {
                2 => _mm_loadl_epi64(row.as_ptr().cast()),
                4 => _mm_loadu_si128(row.as_ptr().cast()),
                _ => unreachable!(),
            }
        }
    }

    /// Writes a whole row, so that the next `load` of it takes the data from one store.
    #[inline(always)]
    fn store<const K: usize>(row: &mut [u32; K], v: __m128i) {
        // SAFETY: each arm writes the `4 * K` bytes of `row`, at any alignment.
        unsafe {
            match K {
                2 => _mm_storel_epi64(row.as_mut_ptr().cast(), v),
                4 => _mm_storeu_si128(row.as_mut_ptr().cast(), v),
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    pub(super) fn offer_slot<const K: usize>(
        prices: &[u32; K],
        keys: &[u32; K],
        dearest: u32,
        np: u32,
        rep0: u32,
    ) -> Option<usize> {
        let (row, keys) = (load(prices), load(keys));
        // SAFETY: register-only SSE2 operations, which this module is compiled for.
        let s = unsafe {
            let hit = _mm_or_si128(
                _mm_cmpeq_epi32(row, _mm_set1_epi32(DP_INF as i32)),
                _mm_cmpeq_epi32(keys, _mm_set1_epi32(rep0 as i32)),
            );
            let worst = _mm_cmpeq_epi32(row, _mm_set1_epi32(dearest as i32));
            // One mask, the slots of `hit` below those of `worst`: its lowest bit is the
            // slot, modulo `K`.
            if K == 2 {
                let mask = _mm_movemask_ps(_mm_castsi128_ps(_mm_unpacklo_epi64(hit, worst)));
                (mask.trailing_zeros() & 1) as usize
            } else {
                // Two bits per slot.
                let mask = _mm_movemask_epi8(_mm_packs_epi32(hit, worst));
                ((mask.trailing_zeros() >> 1) & 3) as usize
            }
        };
        // That slot alone decides. Testing `dearest` first, as `scan_slots` does, was measured
        // slower: one more branch to mispredict.
        (np < prices[s]).then_some(s)
    }

    #[inline(always)]
    pub(super) fn fill_slot<const K: usize>(
        prices: &mut [u32; K],
        keys: &mut [u32; K],
        s: usize,
        np: u32,
        rep0: u32,
    ) -> u32 {
        let lane = load(&LANES.0[s]);
        // SAFETY: register-only SSE2 operations, which this module is compiled for.
        let put = |row: __m128i, v: u32| unsafe {
            let v = _mm_and_si128(lane, _mm_set1_epi32(v as i32));
            _mm_or_si128(_mm_andnot_si128(lane, row), v)
        };
        store(prices, put(load(prices), np));
        store(keys, put(load(keys), rep0));
        prices.iter().fold(0, |max, &p| max.max(p))
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
use slot_rows_scalar as slot_rows;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use slot_rows_sse2 as slot_rows;

/// Offers the state `node()` (first repeat distance `rep0`) at price `np` to DP position
/// `pos`, building it only when kept.
///
/// One slot (`K == 1`): kept when strictly cheaper. Several: the position's `K` slots
/// hold distinct `rep0`, filled in order and never emptied; a state replaces the slot
/// with its `rep0` when cheaper, else takes the first empty slot, else evicts the
/// dearest slot when cheaper than it.
///
/// # Safety
/// `(pos + 1) * price_stride(K) <= dp_price.len()` and `(pos + 1) * K <= dp.nodes.len()`.
#[inline(always)]
unsafe fn relax_state<const K: usize>(
    dp_price: &mut [u32],
    dp: &mut DpNodes<K>,
    pos: usize,
    np: u32,
    rep0: u32,
    node: impl FnOnce() -> OptNode,
) {
    // SAFETY: every index below is `< (pos + 1) * price_stride(K)` in `dp_price` and
    // `< (pos + 1) * K` in `dp.nodes` (caller contract). So it is in `dp.keys` where that is
    // used: `DpNodes::new` makes it as long as the nodes with two or four states, except in
    // tests that scan. `offer_slot` returns slots of `prices`. `dearest`, `prices` and
    // `keys` share no word.
    unsafe {
        if K == 1 {
            let dst_p = dp_price.get_unchecked_mut(pos);
            if np < *dst_p {
                *dst_p = np;
                *dp.nodes.get_unchecked_mut(pos) = node();
            }
            return;
        }
        if K > 4 || (cfg!(test) && dp.keys.is_empty()) {
            return scan_slots::<K>(dp_price, dp.nodes, pos, np, rep0, node);
        }
        debug_assert!((pos + 1) * (K + 1) <= dp_price.len() && (pos + 1) * K <= dp.keys.len());
        let tb = dp_price.as_mut_ptr().add(pos * (K + 1));
        let (dearest, prices) = (&mut *tb, &mut *tb.add(1).cast::<[u32; K]>());
        let keys = &mut *dp.keys.as_mut_ptr().add(pos * K).cast::<[u32; K]>();
        let Some(s) = slot_rows::offer_slot(prices, keys, *dearest, np, rep0) else { return };
        *dearest = slot_rows::fill_slot(prices, keys, s, np, rep0);
        *dp.nodes.get_unchecked_mut(pos * K + s) = node();
    }
}

/// `relax_state` for several slots without key rows: reads the `rep0` of the nodes.
///
/// # Safety
/// `(pos + 1) * price_stride(K) <= dp_price.len()` and `(pos + 1) * K <= dp.len()`.
#[inline(always)]
unsafe fn scan_slots<const K: usize>(
    dp_price: &mut [u32],
    dp: &mut [OptNode],
    pos: usize,
    np: u32,
    rep0: u32,
    node: impl FnOnce() -> OptNode,
) {
    // SAFETY: every index below is `< (pos + 1) * price_stride(K)` in `dp_price` and
    // `< (pos + 1) * K` in `dp` (caller contract).
    unsafe {
        let tb = pos * (K + 1);
        // Most offers lose: one no cheaper than every slot can neither replace the slot
        // with its `rep0` nor evict one.
        if np >= *dp_price.get_unchecked(tb) {
            return;
        }
        let row: [u32; K] = core::ptr::read(dp_price.as_ptr().add(tb + 1).cast());
        let base = pos * K;
        let mut dst = None;
        for (s, &p) in row.iter().enumerate() {
            if p >= DP_INF || dp.get_unchecked(base + s).rep[0] == rep0 {
                if np >= p {
                    return;
                }
                dst = Some(s);
                break;
            }
        }
        // No empty slot and none with this `rep0`: evict the first dearest.
        let s = dst.unwrap_or_else(|| {
            let mut worst = 0;
            for t in 1..K {
                if row[t] > row[worst] {
                    worst = t;
                }
            }
            worst
        });
        *dp_price.get_unchecked_mut(tb + 1 + s) = np;
        *dp.get_unchecked_mut(base + s) = node();
        let mut dearest = np;
        for (t, &p) in row.iter().enumerate() {
            if t != s && p > dearest {
                dearest = p;
            }
        }
        *dp_price.get_unchecked_mut(tb) = dearest;
    }
}

/// Whether the token row `t` is at most `delta` cheaper than `b` in every length class. A
/// state `delta` dearer than another then offers no match for less with `t` than that one
/// did with `b`.
#[inline(always)]
fn adv_within(b: &[u16; 12], t: &[u16; 12], delta: u32) -> bool {
    #[cfg(test)]
    if !VEC_ADV.get() {
        return adv_within_scalar(b, t, delta);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        adv_within_sse2(b, t, delta)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        adv_within_scalar(b, t, delta)
    }
}

/// The reference for `adv_within_sse2`.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "sse2"))))]
#[inline(always)]
fn adv_within_scalar(b: &[u16; 12], t: &[u16; 12], delta: u32) -> bool {
    let adv = b.iter().zip(t).fold(0, |adv, (&b, &t)| adv.max(b.saturating_sub(t)));
    u32::from(adv) <= delta
}

/// `adv_within_scalar` on whole rows.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn adv_within_sse2(b: &[u16; 12], t: &[u16; 12], delta: u32) -> bool {
    use core::arch::x86_64::*;
    // SAFETY: the loads read entries 0..8 and 4..12 of rows of 12, at any alignment; the
    // rest are register-only SSE2 operations, which this function is compiled for.
    unsafe {
        // No row is cheaper by more than `u16::MAX`.
        let delta = _mm_set1_epi16(delta.min(u32::from(u16::MAX)) as i16);
        // What exceeds `delta` in the eight classes from `at` on.
        let excess = |at: usize| {
            let b = _mm_loadu_si128(b.as_ptr().add(at).cast());
            let t = _mm_loadu_si128(t.as_ptr().add(at).cast());
            _mm_subs_epu16(_mm_subs_epu16(b, t), delta)
        };
        let excess = _mm_or_si128(excess(0), excess(4));
        _mm_movemask_epi8(_mm_cmpeq_epi8(excess, _mm_setzero_si128())) == 0xFFFF
    }
}

/// The lanes of `cand` (prices offered to the single-state DP positions `pos..pos + 8`,
/// one each) under their position's price: those `relax_state` keeps. Lanes outside
/// `lanes` are left out.
///
/// # Safety
/// `pos + 8 <= dp_price.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn cheaper8(dp_price: &[u32], pos: usize, cand: core::arch::x86_64::__m256i, lanes: u32) -> u32 {
    use core::arch::x86_64::*;
    debug_assert!(pos + 8 <= dp_price.len());
    // SAFETY: the eight prices read end at `pos + 8 <= dp_price.len()` (caller contract).
    unsafe {
        let price = _mm256_loadu_si256(dp_price.as_ptr().add(pos).cast());
        // Unsigned `cand >= price`: prices pass `i32::MAX` (`DP_INF`).
        let refused = _mm256_cmpeq_epi32(_mm256_max_epu32(cand, price), cand);
        !(_mm256_movemask_ps(_mm256_castsi256_ps(refused)) as u32) & lanes
    }
}

/// `PriceModel::extra_ml_lut` as 32-bit lanes, zero below length 13 (no extra bits) and
/// padded so that a vector may start at length 26.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn extra_ml_lanes(pm: &PriceModel) -> [u32; 40] {
    let mut t = [0u32; 40];
    for (l, v) in t.iter_mut().enumerate().take(36).skip(13) {
        *v = u32::from(pm.extra_ml_lut[l]);
    }
    t
}

/// One forward optimal-parse DP pass over `src[blk_pos..blk_end]`.
///
/// Every position holds up to `K` states (slot `s` of position `i` at index `i * K + s`);
/// each edge records the slot it leaves from, so `backtrack_dp` follows the exact state
/// sequence. `K == 1` is the classic single-state parse.
///
/// Invariants used by the unchecked accesses below (entry-asserted where cheap):
/// - `blk_end == blk_pos + blk_len <= src.len()`; `dp_price` holds
///   `(blk_len + 1) * price_stride(K)` entries or more, `dp` `(blk_len + 1) * K` (and
///   behind them the key rows of `DpNodes`, if they fit), `m_start` `> blk_len`.
/// - `m_start` holds non-decreasing offsets `<= blk_matches.len()` (the match-collection
///   loops store `blk_matches.len()` before each extension), and every match
///   distance `d` at relative position `i` satisfies `1 <= d <= blk_pos + i` (BT4/LDM finder).
/// - Every relaxation target is `<= blk_len`: lengths are clamped to `rem = blk_len - i`,
///   and the lookahead target `i + ml + 1 + ml2 <= blk_len` because `match_len` is bounded
///   by `blk_end`.
/// - Token indices stay `< 244` (`r * 48 + llc + 44 <= 4 * 48 + 3 + 44 = 239`, short-rep
///   `240 + llc <= 243`), offset slots `< 64`, `extra_ml_lut` lengths `<= 32 < 36`.
#[allow(clippy::too_many_arguments)] // Hot monomorphized DP kernel: a params struct would add
// indirection on every relaxation for no clarity gain; arguments map 1:1 to caller state.
fn run_dp_pass<const REPLAY: bool, const LIT_MODE: u8, const DO_LA: bool, const K: usize>(
    src: &[u8],
    blk_pos: usize,
    blk_len: usize,
    blk_end: usize,
    nice_cap: u32,
    saved_rep: &[u32; 4],
    start_run: u32,
    pm: &PriceModel,
    m_start: &[u32],
    blk_matches: &[u32],
    dp_price: &mut [u32],
    dp: &mut [OptNode],
    search: &mut OptSearch,
    states: DpStates,
) {
    let stride = K;
    let pstride = price_stride(K);
    assert!(
        (K == 1 || states.slots == K)
            && blk_end == blk_pos + blk_len
            && blk_end <= src.len()
            && (1..=OptNode::MAX_SLOTS).contains(&stride)
            && dp_price.len() >= (blk_len + 1) * pstride
            && dp.len() >= (blk_len + 1) * stride
            && m_start.len() > blk_len
            && m_start[blk_len] as usize <= blk_matches.len()
    );
    // Every position holds `stride` slots: in bounds by the assert.
    dp_price[..(blk_len + 1) * pstride].fill(DP_INF);
    // A carried literal run arrives paid for: its next byte's run-length increment may
    // be negative.
    dp_price[price_idx(K, 0, 0)] = pm.extra_ll_cost(start_run);
    // Stays empty with the encoder's arrays, which leave room for the key rows.
    let mut own_keys = Vec::new();
    let dp = &mut DpNodes::<K>::new(dp, blk_len + 1, &mut own_keys);
    dp.nodes[0] = OptNode::literal(*saved_rep, start_run, 0);
    if let Some(key) = dp.keys.first_mut() {
        *key = saved_rep[0];
    }

    /// Relaxes the match edge from slot `par` to DP position `dst_idx` with price `np`.
    ///
    /// # Safety
    /// `dst_idx <= blk_len` (the `relax_state` contract under the entry assert).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn relax_match<const K: usize>(
        dp_price: &mut [u32],
        dp: &mut DpNodes<K>,
        dst_idx: usize,
        np: u32,
        ml: u32,
        otype: u8,
        off: u32,
        new_rep: &[u32; 4],
        par: usize,
    ) {
        debug_assert_eq!(off, new_rep[0]);
        // SAFETY: caller guarantees `dst_idx <= blk_len`.
        unsafe {
            relax_state::<K>(dp_price, dp, dst_idx, np, off, || {
                OptNode::matched(*new_rep, ml, 0, otype, par)
            });
        }
    }

    /// Relaxes the match edges of lengths `lo..=hi` from the single state at `i`, eight
    /// lengths at a time. Length `l` costs `tr[min(l - 2, 11)] + lutx[l]` on top of its base
    /// price: lane `l - 2` of `head` up to length 9, `rest` from 10 on.
    ///
    /// Same DP entries as `relax_match` length by length: every length has its own target
    /// position, and `cheaper8` only drops offers `relax_state` refuses. With several
    /// states per position the refusal prices are not contiguous, and gathering them was
    /// measured slower than the scalar loop.
    ///
    /// # Safety
    /// `K == 1`, `2 <= lo <= hi <= 32`, `i + hi <= blk_len` and `i + 33 <= blk_len` (the
    /// prices of eight positions are read from `i + 26` at most).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn relax_lens<const K: usize>(
        dp_price: &mut [u32],
        dp: &mut DpNodes<K>,
        i: usize,
        lo: u32,
        hi: u32,
        head: core::arch::x86_64::__m256i,
        rest: u32,
        tr: &[u16; 12],
        lutx: &[u32; 40],
        otype: u8,
        off: u32,
        new_rep: &[u32; 4],
        par: usize,
    ) {
        use core::arch::x86_64::*;
        debug_assert!(K == 1 && 2 <= lo && lo <= hi && hi <= 32);
        // Lanes `k` of the vector starting at length `s` with `lo <= s + k <= hi`
        // (`s <= hi` and `lo <= s + 7` where it is called).
        let lanes = |s: u32| -> u32 {
            let top = (hi + 1 - s).min(8);
            let bot = lo.saturating_sub(s);
            ((1u32 << top) - 1) & !((1u32 << bot) - 1)
        };
        // SAFETY: `cheaper8` reads the prices of positions `i + s..i + s + 8`, `s <= 26`,
        // all `<= blk_len` (caller contract); a kept lane `k` is a length `s + k` within
        // `lo..=hi`, so `i + s + k <= blk_len` for `relax_match`. `tr` holds 12 entries
        // (8 read from 0, 4 from 8) and `lutx` 40 (8 read from 10, 18 and 26).
        unsafe {
            // A macro, not a closure: the four uses must inline.
            macro_rules! step {
                ($s:expr, $cand:expr) => {{
                    let s: u32 = $s;
                    let cand: __m256i = $cand;
                    let mut m = cheaper8(dp_price, i + s as usize, cand, lanes(s));
                    if m != 0 {
                        let mut np = [0u32; 8];
                        _mm256_storeu_si256(np.as_mut_ptr().cast(), cand);
                        while m != 0 {
                            let k = m.trailing_zeros();
                            m &= m - 1;
                            relax_match::<K>(
                                dp_price,
                                dp,
                                i + (s + k) as usize,
                                np[k as usize],
                                s + k,
                                otype,
                                off,
                                new_rep,
                                par,
                            );
                        }
                    }
                }};
            }
            if lo <= 9 {
                let tok = _mm256_cvtepu16_epi32(_mm_loadu_si128(tr.as_ptr().cast()));
                step!(2, _mm256_add_epi32(head, tok));
            }
            if hi >= 10 {
                let rest = _mm256_set1_epi32(rest as i32);
                if lo <= 17 {
                    // Lengths 10..=12 take `tr[8..=10]`, 13..=17 `tr[11]` and their extra bits.
                    let tok = _mm256_permutevar8x32_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadl_epi64(tr.as_ptr().add(8).cast())),
                        _mm256_setr_epi32(0, 1, 2, 3, 3, 3, 3, 3),
                    );
                    let extra = _mm256_loadu_si256(lutx.as_ptr().add(10).cast());
                    step!(10, _mm256_add_epi32(rest, _mm256_add_epi32(tok, extra)));
                }
                if hi >= 18 {
                    let rest = _mm256_add_epi32(rest, _mm256_set1_epi32(i32::from(tr[11])));
                    if lo <= 25 {
                        let extra = _mm256_loadu_si256(lutx.as_ptr().add(18).cast());
                        step!(18, _mm256_add_epi32(rest, extra));
                    }
                    if hi >= 26 {
                        let extra = _mm256_loadu_si256(lutx.as_ptr().add(26).cast());
                        step!(26, _mm256_add_epi32(rest, extra));
                    }
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(unused_variables))] // `prof` counts in test builds only
    fn try_match<const REPLAY: bool, const LIT_MODE: u8, const CHECK_LA: bool, const K: usize>(
        dp_price: &mut [u32],
        dp: &mut DpNodes<K>,
        par: usize,
        src: &[u8],
        pm: &PriceModel,
        search: &mut OptSearch,
        prof: &mut DpProf,
        cur_price: u32,
        new_rep: &[u32; 4],
        i: usize,
        abs_p: usize,
        blk_len: usize,
        blk_end: usize,
        tok_ot: &[u16; 12],
        ml: u32,
        otype: u8,
        off: u32,
        off_cost: u32,
    ) {
        if REPLAY && search.exhausted {
            return;
        }
        let m = ml - 2;
        let mlc = if m < 11 { m } else { 11 };
        let ml_u = ml as usize;
        // SAFETY: (run_dp_pass invariants) `mlc <= 11`; `i + ml <= blk_len` is a valid DP
        // index. The lookahead reads `abs_p + ml + 1..+3 <= blk_end` (`i + ml + 3 <= blk_len`)
        // and the same span `off <= abs_p` bytes earlier; `match_len` gets
        // `second - off < second <= blk_end <= src.len()`; `dst2_idx <= blk_len` because
        // `ml2 - 2 <= blk_end - second`; `mlc2 <= 11`.
        unsafe {
            let np = cur_price
                + *tok_ot.get_unchecked(mlc as usize) as u32
                + off_cost
                + pm.extra_ml_cost(ml);
            relax_match::<K>(dp_price, dp, i + ml_u, np, ml, otype, off, new_rep, par);
            // LZMA lookahead: match + 1 literal + rep0 match (at same `off`)!
            if CHECK_LA
                && i + ml_u + 3 <= blk_len
                && load_u16_le(src.as_ptr().add(abs_p + ml_u + 1))
                    == load_u16_le(src.as_ptr().add(abs_p + ml_u + 1 - off as usize))
            {
                let off_u = off as usize;
                let second = abs_p + ml_u + 3;
                let ml2 = 2
                    + search.match_len::<REPLAY>(
                        src,
                        second - off_u,
                        second,
                        blk_end,
                        512 - 2,
                    );
                #[cfg(test)]
                {
                    prof.la_hits += 1;
                    prof.la_bytes += ml2 as u64;
                }
                let lcost2 = pm.lit_cost_mode::<LIT_MODE>(src, abs_p + ml_u, off);
                let m2 = (ml2 as u32) - 2;
                let mlc2 = if m2 < 11 { m2 } else { 11 };
                let tok_c2 = pm.tok_ctx(src, abs_p + ml_u);
                let np2 = np
                    + lcost2
                    + *pm
                        .tok_dp
                        .get_unchecked(tok_c2)
                        .get_unchecked(1)
                        .get_unchecked(0)
                        .get_unchecked(mlc2 as usize) as u32
                    + pm.extra_ml_cost(ml2 as u32);
                let dst2_idx = i + ml_u + 1 + ml2;
                relax_state::<K>(dp_price, dp, dst2_idx, np2, off, || {
                    OptNode::matched(*new_rep, ml2 as u32, ml, otype, par)
                });
            }
        }
    }

    let ParseTune { vec_relax, skip_sec_reps } = parse_tune();
    // Eight lengths at a time (`relax_lens`): single-state passes, where the target has
    // the instructions.
    let wide_ok =
        vec_relax && K == 1 && cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let lutx = extra_ml_lanes(pm);
    let mut cnt = DpProf::default();
    let src_ptr = src.as_ptr();
    let mut i: usize = 0;
    while i < blk_len {
        // Past a long rep0 run of distance one, the parse resumes at its end.
        let mut next_i = i + 1;
        // The cheapest state expands every edge, first; the others are secondary.
        let (mut best, mut best_price) = (0, 0);
        if K > 1 {
            let row = &dp_price[price_idx(K, i, 0)..price_idx(K, i, K)];
            for s in 1..stride {
                if row[s] < row[best] {
                    best = s;
                }
            }
            best_price = row[best];
        }
        // The cheapest state's normal-match token row, once it relaxed its normal matches.
        let mut best_t4: Option<&[u16; 12]> = None;
        // The cheapest state's repeat distances and token rows, once it offered every
        // repeat match.
        let mut best_reps: Option<([u32; 4], &[[u16; 12]; 5])> = None;
        'slots: for n in 0..stride {
            let par = if n == 0 {
                best
            } else if n <= best {
                n - 1
            } else {
                n
            };
            // SAFETY: `price_idx(K, i, par) < (blk_len + 1) * pstride` (entry assert).
            let cur_price = unsafe { *dp_price.get_unchecked(price_idx(K, i, par)) };
            if cur_price >= DP_INF {
                // Slots fill in order: the rest are empty too.
                break;
            }
            let secondary = K > 1 && par != best;
            #[cfg(test)]
            {
                cnt.states += 1;
            }
            // SAFETY: as above, `< dp.nodes.len()`.
            let (cur_rep, cur_lit_run, run_par) = unsafe {
                let n = dp.nodes.get_unchecked(i * stride + par);
                (n.rep, n.lit_run(), n.parent())
            };
            // A literal edge keeps the slot its run started from.
            let lit_par = if K > 1 && cur_lit_run > 0 { run_par } else { par };
            let abs_p = blk_pos + i;
            let rem = blk_len - i;
            let llc = cur_lit_run.min(3);
            let tok_c = pm.tok_ctx(src, abs_p.wrapping_sub(cur_lit_run as usize));
            let tok_ll = &pm.tok_dp[tok_c][llc as usize];

            // (A) Literal transition: i -> i + 1
            {
                let lcost = pm.lit_cost_mode::<LIT_MODE>(src, abs_p, cur_rep[0]);
                let add_ell = if cur_lit_run < 36 {
                    i32::from(pm.extra_ll_inc[cur_lit_run as usize])
                } else {
                    pm.extra_ll_cost(cur_lit_run + 1) as i32 - pm.extra_ll_cost(cur_lit_run) as i32
                };
                // cur_price already includes the full cost of the old run.
                let np = (cur_price + lcost).strict_add_signed(add_ell);
                // SAFETY: `i + 1 <= blk_len` (entry assert).
                unsafe {
                    relax_state::<K>(dp_price, dp, i + 1, np, cur_rep[0], || {
                        OptNode::literal(cur_rep, cur_lit_run + 1, lit_par)
                    });
                }
            }

            // (A2) Short-rep transition (ml=1 at rep0): i -> i + 1
            if cur_rep[0] > 0
                && (cur_rep[0] as usize) <= abs_p
                // SAFETY: `abs_p < blk_end <= src.len()` and `abs_p - rep0 < abs_p`.
                && unsafe { *src_ptr.add(abs_p) == *src_ptr.add(abs_p - cur_rep[0] as usize) }
            {
                let np = cur_price + pm.short_rep_dp[tok_c][llc as usize] as u32;
                // SAFETY: `i + 1 <= blk_len` (entry assert).
                unsafe {
                    relax_state::<K>(dp_price, dp, i + 1, np, cur_rep[0], || {
                        OptNode::matched(cur_rep, 1, 0, 0, par)
                    });
                }
            }

            if rem < 2 {
                continue;
            }

            // (B) Rep matches (rep0..rep3)
            // SAFETY: `rem >= 2`, so `abs_p + 1 < blk_end <= src.len()`.
            let cur_u16 = unsafe { load_u16_le(src_ptr.add(abs_p)) };
            for (r, &d) in cur_rep.iter().enumerate() {
                if d == 0 || (d as usize) > abs_p {
                    continue;
                }
                let d_u = d as usize;
                // SAFETY: `1 <= d <= abs_p`, so the 2 bytes at `abs_p - d` precede `abs_p + 2`.
                if unsafe { load_u16_le(src_ptr.add(abs_p - d_u)) } == cur_u16 {
                    // A secondary state's repeat match at a distance the cheapest state
                    // holds too reaches the states (`rep0 = d`) that one already offered,
                    // with the same lengths and lookahead: it can only win by a cheaper
                    // token row. Skipping it changes no DP entry. Distance 1 is left out:
                    // its length limit depends on the slot it sits in.
                    if skip_sec_reps
                        && !REPLAY
                        && secondary
                        && d != 1
                        && let Some((b_rep, b_rows)) = best_reps
                        && let Some(rb) = b_rep.iter().position(|&x| x == d)
                    {
                        if adv_within(&b_rows[rb], &tok_ll[r], cur_price - best_price) {
                            #[cfg(test)]
                            {
                                cnt.sec_skips += 1;
                            }
                            continue;
                        }
                    }
                    let rle = d == 1 && r == 0;
                    let limit = if rle {
                        if REPLAY { 256 } else { rem }
                    } else {
                        1024
                    };
                    let start = abs_p + 2;
                    // SAFETY: `start - d < start = abs_p + 2 <= blk_end <= src.len()`.
                    let max_ml = 2 + unsafe {
                        search.match_len::<REPLAY>(src, start - d_u, start, blk_end, limit - 2)
                    };
                    #[cfg(test)]
                    {
                        cnt.rep_hits += 1;
                        cnt.rep_bytes += max_ml as u64;
                    }
                    if REPLAY {
                        if search.exhausted {
                            return;
                        }
                    } else if rle && max_ml >= 256 {
                        search.changed = true;
                        try_match::<REPLAY, LIT_MODE, true, K>(
                            dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &cur_rep, i, abs_p,
                            blk_len, blk_end, &tok_ll[0], max_ml as u32, 0, 1, 0,
                        );
                        next_i = next_i.max(i + max_ml);
                        continue 'slots;
                    }
                    let mut new_rep = cur_rep;
                    apply_rep_update(&mut new_rep, r as u8, d);
                    let tr = &tok_ll[r];
                    let max_ml32 = max_ml as u32;
                    let lim = max_ml32.min(32);
                    #[cfg(test)]
                    {
                        cnt.rep_relax += u64::from(lim.min(max_ml32 - 1).saturating_sub(1));
                        if max_ml32 > lim {
                            cnt.rep_relax += u64::from(max_ml32 - (lim + 1).max(max_ml32 - 2));
                        }
                    }
                    if !REPLAY {
                        // Split ranges (2..=12, 13..=32) to eliminate inner-loop branches and
                        // extra_ml checks.
                        let no_la_end = lim.min(max_ml32 - 1);
                        let end12 = no_la_end.min(12);
                        let wide = wide_ok && no_la_end > WIDE_RELAX_MIN && i + 33 <= blk_len;
                        // SAFETY: `l < max_ml <= rem`, so `i + l <= blk_len` is a valid DP index;
                        // `(l - 2) <= 10 < 12`; `l <= 32 < 36` for `extra_ml_lut`.
                        unsafe {
                            if wide {
                                #[cfg(test)]
                                {
                                    cnt.wide += 1;
                                }
                                // SAFETY: lengths `2..=no_la_end <= 32`, `no_la_end < max_ml
                                // <= rem`, and `i + 33 <= blk_len` (`wide`).
                                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                                relax_lens::<K>(
                                    dp_price,
                                    dp,
                                    i,
                                    2,
                                    no_la_end,
                                    core::arch::x86_64::_mm256_set1_epi32(cur_price as i32),
                                    cur_price,
                                    tr,
                                    &lutx,
                                    r as u8,
                                    d,
                                    &new_rep,
                                    par,
                                );
                            } else {
                                for l in 2..=end12 {
                                    let np = cur_price + *tr.get_unchecked((l - 2) as usize) as u32;
                                    relax_match::<K>(
                                        dp_price, dp, i + l as usize, np, l, r as u8, d, &new_rep, par,
                                    );
                                }
                                if no_la_end >= 13 {
                                    let base13 = cur_price + tr[11] as u32;
                                    for l in 13..=no_la_end {
                                        let np = base13
                                            + *pm.extra_ml_lut.get_unchecked(l as usize) as u32;
                                        relax_match::<K>(
                                            dp_price, dp, i + l as usize, np, l, r as u8, d, &new_rep,
                                            par,
                                        );
                                    }
                                }
                            }
                            if max_ml32 > lim {
                                let base13 = cur_price + tr[11] as u32;
                                let lo = (lim + 1).max(max_ml32 - 2);
                                for l in lo..max_ml32 {
                                    let np = base13 + pm.extra_ml_cost(l);
                                    relax_match::<K>(
                                        dp_price, dp, i + l as usize, np, l, r as u8, d, &new_rep,
                                        par,
                                    );
                                }
                            }
                        }
                        try_match::<REPLAY, LIT_MODE, DO_LA, K>(
                            dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                            blk_len, blk_end, tr, max_ml32, r as u8, d, 0,
                        );
                    } else {
                        let no_la_lim = lim.min(max_ml32 - 1);
                        for l in 2..=no_la_lim {
                            try_match::<REPLAY, LIT_MODE, false, K>(
                                dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                                blk_len, blk_end, tr, l, r as u8, d, 0,
                            );
                        }
                        if max_ml32 > lim {
                            let lo = (lim + 1).max(max_ml32 - 2);
                            for l in lo..max_ml32 {
                                try_match::<REPLAY, LIT_MODE, false, K>(
                                    dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i,
                                    abs_p, blk_len, blk_end, tr, l, r as u8, d, 0,
                                );
                            }
                        }
                        try_match::<REPLAY, LIT_MODE, DO_LA, K>(
                            dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                            blk_len, blk_end, tr, max_ml32, r as u8, d, 0,
                        );
                    }
                }
            }

            if K > 1 && !secondary {
                best_reps = Some((cur_rep, tok_ll));
            }

            // (C) Normal BT4 matches — hoist offset slot, extra-bits tail, rep update, and split
            //     length ranges (2..=4, 5..=12, 13..=32) with unit-stride `tok_dp` access.
            // SAFETY: `i + 1 <= blk_len < m_start.len()` (entry assert).
            let ms = unsafe { *m_start.get_unchecked(i) as usize };
            // SAFETY: as above.
            let me = unsafe { *m_start.get_unchecked(i + 1) as usize };
            assert!(ms <= me && me <= blk_matches.len());
            let t4 = &tok_ll[4];
            if K > 1 && !secondary {
                best_t4 = Some(t4);
            } else if let Some(bt4) = best_t4 {
                // A secondary state's normal match reaches the state (`rep0 = d`) the
                // cheapest state's same match already offered, at the same offset, length
                // and lookahead prices: it can only win by a cheaper token row (another
                // run class or token position). Skipping it changes no DP entry.
                if adv_within(bt4, t4, cur_price - best_price) {
                    continue;
                }
            }
            let tok11 = t4[11] as u32;
            let mut prev_l: u32 = 1;
            let mut wi = ms;
            while wi < me {
                // SAFETY: `wi < me <= blk_matches.len()` (asserted per `i`).
                let word = unsafe { *blk_matches.get_unchecked(wi) };
                wi += 1;
                let code = word >> DIST_BITS;
                let raw_len = if code == 31 {
                    if wi >= me {
                        break;
                    }
                    let ext = unsafe { *blk_matches.get_unchecked(wi) };
                    wi += 1;
                    ext
                } else {
                    code + 2
                };
                let ml = raw_len.min(rem as u32);
                let d = (word & ((1 << DIST_BITS) - 1)) + 1;
                if ml < 2 {
                    continue;
                }
                let (slot, tail) = pm.offset_slot_tail(d);
                // `offset_slot_tail` returns `slot <= 63` for any `u32` distance (mask is a no-op).
                let oc5 = pm.off_slot[3][slot & 63] as u32 + tail;
                let new_rep = [d, cur_rep[0], cur_rep[1], cur_rep[2]];
                let l_start = (prev_l + 1).max(2);
                let l_end = ml.min(32);
                let is_exact = !REPLAY && (ml < nice_cap || ml as usize == rem);
                #[cfg(test)]
                {
                    cnt.norm_matches += 1;
                    cnt.norm_relax += u64::from((l_end.min(ml - 1) + 1).saturating_sub(l_start));
                    if ml > l_end {
                        cnt.norm_relax += u64::from(ml - (l_end + 1).max(ml - 2));
                    }
                }
                if is_exact {
                    let no_la_end = l_end.min(ml - 1);
                    let wide =
                        wide_ok && no_la_end + 1 >= l_start + WIDE_RELAX_MIN && i + 33 <= blk_len;
                    // SAFETY: `l < ml <= rem`, so `i + l <= blk_len` is a valid DP index;
                    // `(l - 2) <= 10 < 12`; `idx = l - 2 <= 2` and `slot <= 63` for `off_slot`;
                    // `l <= 32 < 36` for `extra_ml_lut`.
                    unsafe {
                        if wide {
                            #[cfg(test)]
                            {
                                cnt.wide += 1;
                            }
                            // SAFETY: lengths `l_start..=no_la_end`, `2 <= l_start`,
                            // `no_la_end <= 32` and `no_la_end < ml <= rem`; `i + 33 <=
                            // blk_len` (`wide`); `slot <= 63` for `off_slot`.
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                            {
                                use core::arch::x86_64::{_mm256_set1_epi32, _mm256_setr_epi32};
                                // Lengths 2..=4 have their own offset-slot price, 5 and up `oc5`.
                                let far = (cur_price + oc5) as i32;
                                let head = if l_start <= 4 {
                                    let near = |idx: usize| {
                                        (cur_price
                                            + tail
                                            + *pm.off_slot.get_unchecked(idx).get_unchecked(slot) as u32)
                                            as i32
                                    };
                                    _mm256_setr_epi32(near(0), near(1), near(2), far, far, far, far, far)
                                } else {
                                    _mm256_set1_epi32(far)
                                };
                                relax_lens::<K>(
                                    dp_price,
                                    dp,
                                    i,
                                    l_start,
                                    no_la_end,
                                    head,
                                    cur_price + oc5,
                                    t4,
                                    &lutx,
                                    4,
                                    d,
                                    &new_rep,
                                    par,
                                );
                            }
                        } else {
                            // Range 2..=4: length-dependent offset slot, zero extra_ml.
                            let e4 = no_la_end.min(4);
                            if l_start <= e4 {
                                let base_t = cur_price + tail;
                                for l in l_start..=e4 {
                                    let idx = (l - 2) as usize;
                                    let np = base_t
                                        + *t4.get_unchecked(idx) as u32
                                        + *pm.off_slot.get_unchecked(idx).get_unchecked(slot) as u32;
                                    relax_match::<K>(
                                        dp_price, dp, i + l as usize, np, l, 4, d, &new_rep, par,
                                    );
                                }
                            }
                            // Range 5..=12: constant oc5, zero extra_ml.
                            let s5 = l_start.max(5);
                            let e12 = no_la_end.min(12);
                            if s5 <= e12 {
                                let base5 = cur_price + oc5;
                                for l in s5..=e12 {
                                    let np = base5 + *t4.get_unchecked((l - 2) as usize) as u32;
                                    relax_match::<K>(
                                        dp_price, dp, i + l as usize, np, l, 4, d, &new_rep, par,
                                    );
                                }
                            }
                            // Range 13..=32: constant tok11 + oc5, table-lookup extra_ml_lut.
                            let s13 = l_start.max(13);
                            if s13 <= no_la_end {
                                let base13 = cur_price + oc5 + tok11;
                                for l in s13..=no_la_end {
                                    let np = base13 + *pm.extra_ml_lut.get_unchecked(l as usize) as u32;
                                    relax_match::<K>(
                                        dp_price, dp, i + l as usize, np, l, 4, d, &new_rep, par,
                                    );
                                }
                            }
                        }
                        if ml > l_end {
                            let base13 = cur_price + oc5 + tok11;
                            let lo = (l_end + 1).max(ml - 2);
                            for l in lo..ml {
                                let np = base13 + pm.extra_ml_cost(l);
                                relax_match::<K>(
                                    dp_price, dp, i + l as usize, np, l, 4, d, &new_rep, par,
                                );
                            }
                        }
                    }
                    if ml >= l_start {
                        let oc_ml = if ml >= 5 {
                            oc5
                        } else {
                            // `ml - 2 <= 2`, `slot <= 63`: in bounds (mask is a no-op).
                            pm.off_slot[(ml - 2) as usize][slot & 63] as u32 + tail
                        };
                        try_match::<REPLAY, LIT_MODE, DO_LA, K>(
                            dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                            blk_len, blk_end, t4, ml, 4, d, oc_ml,
                        );
                    }
                } else {
                    let no_la_end = l_end.min(ml - 1);
                    for l in l_start..=no_la_end {
                        let oc = if l >= 5 {
                            oc5
                        } else {
                            // `l - 2 <= 2`, `slot <= 63`: in bounds (mask is a no-op).
                            pm.off_slot[(l - 2) as usize][slot & 63] as u32 + tail
                        };
                        try_match::<REPLAY, LIT_MODE, false, K>(
                            dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                            blk_len, blk_end, t4, l, 4, d, oc,
                        );
                    }
                    if ml > l_end {
                        let lo = (l_end + 1).max(ml - 2);
                        for l in lo..ml {
                            try_match::<REPLAY, LIT_MODE, false, K>(
                                dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                                blk_len, blk_end, t4, l, 4, d, oc5,
                            );
                        }
                    }
                    if ml >= l_start {
                        let oc_ml = if ml >= 5 {
                            oc5
                        } else {
                            // `ml - 2 <= 2`, `slot <= 63`: in bounds (mask is a no-op).
                            pm.off_slot[(ml - 2) as usize][slot & 63] as u32 + tail
                        };
                        try_match::<REPLAY, LIT_MODE, DO_LA, K>(
                            dp_price, dp, par, src, pm, search, &mut cnt, cur_price, &new_rep, i, abs_p,
                            blk_len, blk_end, t4, ml, 4, d, oc_ml,
                        );
                    }
                }
                prev_l = ml;
            }
            // At level 6 there are no normal matches inside this span. The
            // edge to its end has already been offered. The deeper levels
            // still explore literal and repeat paths through the interior.
            if K == 1 && !REPLAY && prev_l >= search.skip_len {
                next_i = next_i.max(i + prev_l as usize);
            }
            if REPLAY && search.exhausted {
                return;
            }
        }
        i = next_i;
    }
    #[cfg(test)]
    {
        enc_prof::count(|c| c.dp.add(&cnt));
        if !dp.keys.is_empty() {
            let mut passes = KEY_ROW_PASSES.get();
            passes[usize::from(!own_keys.is_empty())] += 1;
            KEY_ROW_PASSES.set(passes);
        }
    }
}

/// Appends to `seqs` the parse ending in the cheapest state at `blk_len`, following each
/// edge's parent slot. Returns the trailing literal run and that state's repeat distances
/// (the decoder's state after the block).
///
/// The parse may start inside a literal run (`start_run` of `run_dp_pass`): its first
/// run, or the trailing run when it holds no match, then counts the carried bytes too.
pub(super) fn backtrack_dp(
    dp_price: &[u32],
    dp: &[OptNode],
    stride: usize,
    blk_len: usize,
    seqs: &mut Vec<Seq>,
) -> (u32, [u32; 4]) {
    let first = seqs.len();
    let at = |i: usize, s: usize| dp[i * stride + s];
    let end_price = |s: usize| dp_price[price_idx(stride, blk_len, s)];
    let mut cur_s = 0;
    for s in 1..stride {
        if end_price(s) < end_price(cur_s) {
            cur_s = s;
        }
    }
    let end = at(blk_len, cur_s);
    // Each literal edge records the entire run, including runs above 64 KiB.
    let last_ll = end.lit_run();
    let mut cur_i = blk_len.saturating_sub(last_ll as usize);
    if last_ll > 0 {
        cur_s = end.parent();
    }
    while cur_i > 0 {
        let nd = at(cur_i, cur_s);
        let (pre_ml, otype) = nd.match_detail();
        if pre_ml > 0 {
            cur_i -= (nd.ml as usize) + 1 + (pre_ml as usize);
        } else {
            cur_i -= nd.ml as usize;
        }
        cur_s = nd.parent();
        let from = at(cur_i, cur_s);
        let ll = from.lit_run();
        if ll > 0 {
            cur_i = cur_i.saturating_sub(ll as usize);
            cur_s = from.parent();
        }
        if pre_ml > 0 {
            seqs.push(Seq::new(1, nd.ml, nd.rep[0], 0));
            seqs.push(Seq::new(ll, pre_ml, nd.rep[0], otype));
        } else {
            seqs.push(Seq::new(ll, nd.ml, nd.rep[0], otype));
        }
    }
    debug_assert_eq!(cur_s, 0, "every parse starts from the block's single entry state");
    seqs[first..].reverse();
    (last_ll, end.rep)
}

/// Longest match recorded at block-relative position `pos` (0 if none).
#[inline]
fn max_match_len_at(m_start: &[u32], blk_matches: &[u32], pos: usize) -> usize {
    let mut wi = m_start[pos] as usize;
    let me = m_start[pos + 1] as usize;
    let mut best = 0usize;
    while wi < me {
        let word = blk_matches[wi];
        wi += 1;
        let code = word >> DIST_BITS;
        let len = if code == 31 {
            if wi >= me {
                break;
            }
            let ext = blk_matches[wi];
            wi += 1;
            ext as usize
        } else {
            (code + 2) as usize
        };
        if len > best {
            best = len;
        }
    }
    best
}

/// Length of the longest window with `slots` states per position that fits arrays of
/// `prices` and `nodes` entries. The window's end takes a position too.
fn max_window(prices: usize, nodes: usize, slots: usize) -> usize {
    (prices / price_stride(slots)).min(nodes / slots).saturating_sub(1)
}

/// Multi-state DP pass over a block, cut into windows so that `slots` states per
/// position fit the arrays sized for one state per block position. Each window starts
/// from the single cheapest state the previous one ended in, carried literal run
/// included, and matches stop at its end. Appends the parse to `seqs` (cleared first)
/// and returns the trailing literal run, the repeat distances after the block and the
/// parse's price, or `None` when a replay runs out of budget.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dp_windows<const REPLAY: bool, const DO_LA: bool>(
    src: &[u8],
    blk_pos: usize,
    blk_len: usize,
    nice_cap: u32,
    saved_rep: &[u32; 4],
    pm: &PriceModel,
    m_start: &[u32],
    blk_matches: &[u32],
    dp_price: &mut [u32],
    dp: &mut [OptNode],
    seqs: &mut Vec<Seq>,
    search: &mut OptSearch,
    states: DpStates,
) -> Option<(u32, [u32; 4], u64)> {
    let slots = states.slots;
    // Windows of equal length, no longer than the arrays allow.
    let max_win = max_window(dp_price.len(), dp.len(), slots);
    assert!(slots >= 2 && max_win >= 1 && m_start.len() > blk_len);
    let win = blk_len.div_ceil(blk_len.div_ceil(max_win).max(1)).max(1);
    seqs.clear();
    let (mut rep, mut run, mut price) = (*saved_rep, 0u32, 0u64);
    let mut w0 = 0;
    while w0 < blk_len {
        let mut w1 = blk_len.min(w0 + win);
        // Do not split inside a match-collection skip run: if `w1` has no recorded matches
        // because an earlier long match skipped past it, snap `w1` back to that match's
        // start so the next window begins on it with full match visibility.
        if w1 < blk_len && m_start[w1] == m_start[w1 + 1] {
            let mut r = w1;
            while r > w0 && m_start[r] == m_start[r + 1] {
                r -= 1;
            }
            if r > w0 && r + max_match_len_at(m_start, blk_matches, r) > w1 {
                w1 = r;
            }
        }
        let n = w1 - w0;
        macro_rules! pass {
            ($k:literal) => {
                run_dp_pass_mode::<REPLAY, DO_LA, $k>(
                    src,
                    blk_pos + w0,
                    n,
                    blk_pos + w1,
                    nice_cap,
                    &rep,
                    run,
                    pm,
                    &m_start[w0..],
                    blk_matches,
                    dp_price,
                    dp,
                    search,
                    states,
                )
            };
        }
        match slots {
            2 => pass!(2),
            4 => pass!(4),
            #[cfg(any(test, feature = "debug-trace"))]
            8 => pass!(8),
            // Levels keep 1 or 4 states, `LongCover::last_pass` lowers them to 1 or 2, and only
            // `UZ_DP_STATES` or a test asks for 8.
            _ => unreachable!("{slots} DP states"),
        }
        if REPLAY && search.exhausted {
            return None;
        }
        let ends = &dp_price[price_idx(slots, n, 0)..price_idx(slots, n, slots)];
        // The window started at its carried run's price, which `price` already holds. A
        // window can end below that price, so add before subtracting.
        price = price + u64::from(*ends.iter().min().unwrap()) - u64::from(pm.extra_ll_cost(run));
        // The window's trailing run is counted again by the next window's first run.
        (run, rep) = backtrack_dp(dp_price, dp, slots, n, seqs);
        w0 = w1;
    }
    Some((run, rep, price))
}

/// Runs one DP pass with the literal mode of `pm`, single- or multi-state.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dp_pass_mode<const REPLAY: bool, const DO_LA: bool, const K: usize>(
    src: &[u8],
    blk_pos: usize,
    blk_len: usize,
    blk_end: usize,
    nice_cap: u32,
    saved_rep: &[u32; 4],
    start_run: u32,
    pm: &PriceModel,
    m_start: &[u32],
    blk_matches: &[u32],
    dp_price: &mut [u32],
    dp: &mut [OptNode],
    search: &mut OptSearch,
    states: DpStates,
) {
    macro_rules! pass {
        ($mode:literal) => {
            run_dp_pass::<REPLAY, $mode, DO_LA, K>(
                src, blk_pos, blk_len, blk_end, nice_cap, saved_rep, start_run, pm, m_start,
                blk_matches, dp_price, dp, search, states,
            )
        };
    }
    match pm.lit_mode {
        0 => pass!(0),
        1 => pass!(1),
        2 => pass!(2),
        3 => pass!(3),
        4 => pass!(4),
        5 => pass!(5),
        _ => pass!(6),
    }
}

/// Runs the block's DP passes and backtracks the last one into `seqs`. Returns the
/// trailing literal run and the repeat distances after the block (zero run and
/// `saved_rep` when a replay runs out of budget).
///
/// Each pass starts from prices fitted to the parse before it. `fit_last` fits `pm` to the
/// last parse as well, for the next block; without it, nothing may read `pm` before a reset.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dp_passes<const REPLAY: bool>(
    src: &[u8],
    blk_pos: usize,
    blk_len: usize,
    blk_end: usize,
    fit_last: bool,
    nice_cap: u32,
    dp_passes: usize,
    skip_pass0_la: bool,
    saved_rep: &[u32; 4],
    hist: &TableHistory,
    pm: &mut PriceModel,
    hs: &mut Option<Box<LitModeHistScratch>>,
    m_start: &[u32],
    blk_matches: &[u32],
    dp_price: &mut [u32],
    dp: &mut [OptNode],
    seqs: &mut Vec<Seq>,
    search: &mut OptSearch,
    states: DpStates,
) -> (u32, [u32; 4]) {
    let mut last = (0, *saved_rep);
    for pass in 0..dp_passes {
        let do_la = REPLAY || !(pass == 0 && skip_pass0_la);
        // Several states per position, in the last pass only if `last_only`. Windows need
        // two positions of both price rows (`price_stride(slots)`) and DP nodes (`slots`).
        let ms = states.slots > 1
            && (!states.last_only || pass + 1 == dp_passes)
            && dp_price.len() >= 2 * price_stride(states.slots)
            && dp.len() >= 2 * states.slots;
        if ms {
            let parse = if do_la {
                run_dp_windows::<REPLAY, true>(
                    src, blk_pos, blk_len, nice_cap, saved_rep, pm, m_start, blk_matches, dp_price,
                    dp, seqs, search, states,
                )
            } else {
                #[cfg(any(test, feature = "debug-trace"))]
                {
                    run_dp_windows::<REPLAY, false>(
                        src, blk_pos, blk_len, nice_cap, saved_rep, pm, m_start, blk_matches,
                        dp_price, dp, seqs, search, states,
                    )
                }
                // Only pass 0 skips the look-ahead, and with `last_only` it keeps several states
                // only when it is the last pass too: levels 8 and 9, the ones with several
                // states, run two passes or more.
                #[cfg(not(any(test, feature = "debug-trace")))]
                {
                    unreachable!("several DP states without look-ahead")
                }
            };
            let Some((run, rep, _)) = parse else { return (0, *saved_rep) };
            last = (run, rep);
        } else {
            macro_rules! pass {
                ($la:literal) => {
                    run_dp_pass_mode::<REPLAY, $la, 1>(
                        src, blk_pos, blk_len, blk_end, nice_cap, saved_rep, 0, pm, m_start,
                        blk_matches, dp_price, dp, search, states,
                    )
                };
            }
            if do_la {
                pass!(true);
            } else {
                pass!(false);
            }
            if REPLAY && search.exhausted {
                return (0, *saved_rep);
            }
            seqs.clear();
            last = backtrack_dp(dp_price, dp, 1, blk_len, seqs);
        }
        if !REPLAY {
            enc_prof::lap(enc_prof::DP0 + 2 * pass);
        }
        #[cfg(debug_assertions)]
        if let Err(e) = check_parse(src, blk_pos, blk_len, seqs, last.0, saved_rep, &last.1) {
            panic!("illegal parse at block {blk_pos}+{blk_len}, {states:?}: {e}");
        }
        if pass + 1 < dp_passes || fit_last {
            let hs_box = hs.get_or_insert_with(LitModeHistScratch::new);
            let is_last = pass + 1 == dp_passes;
            update_prices_from_parse(src, blk_pos, seqs, last.0, saved_rep, hist, pm, hs_box, is_last);
        }
        if !REPLAY {
            enc_prof::lap(enc_prof::DP0 + 2 * pass + 1);
        }
    }
    last
}

/// Replays a parse of `src[blk_pos..blk_pos + blk_len]` the way the decoder does and
/// checks it: every match copies equal bytes from inside the chunk, every repeat match
/// names the distance the decoder holds, lengths add up, and the repeat distances end
/// at `end_rep`.
#[cfg(any(test, debug_assertions))]
pub(super) fn check_parse(
    src: &[u8],
    blk_pos: usize,
    blk_len: usize,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    end_rep: &[u32; 4],
) -> core::result::Result<(), String> {
    let mut rep = *init_rep;
    let mut pos = blk_pos;
    let end = blk_pos + blk_len;
    for (k, s) in seqs.iter().enumerate() {
        pos += s.ll as usize;
        let (ml, off, ot) = (s.ml as usize, s.off(), s.off_type());
        let expect = match (ml, ot) {
            (0, _) => return Err(format!("seq {k}: empty match")),
            (1, 0) => rep[0],
            (1, _) => return Err(format!("seq {k}: short rep with offset type {ot}")),
            (_, 0..=3) => rep[ot as usize],
            (_, 4) => off,
            _ => return Err(format!("seq {k}: offset type {ot}")),
        };
        if off != expect || off == 0 || off as usize > pos || pos + ml > end {
            return Err(format!("seq {k} at {pos}: ml {ml} off {off} type {ot}, rep {rep:?}"));
        }
        if src[pos..pos + ml] != src[pos - off as usize..pos - off as usize + ml] {
            return Err(format!("seq {k} at {pos}: bytes differ at distance {off}"));
        }
        if ml >= 2 {
            apply_rep_update(&mut rep, ot, off);
        }
        pos += ml;
    }
    pos += last_ll as usize;
    if pos != end {
        return Err(format!("parse covers {} of {blk_len} bytes", pos - blk_pos));
    }
    if rep != *end_rep {
        return Err(format!("repeat distances end at {rep:?}, the DP state holds {end_rep:?}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The generator behind the inputs of `cl::tests`.
    fn xorshift(mut x: u64) -> impl FnMut() -> u32 {
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u32
        }
    }

    /// The inputs of `cl::tests::dp_edge_inputs`: words from a dictionary, records with a
    /// counter, byte runs, and records that repeat across a gap at the same distance.
    fn dp_edge_inputs() -> [Vec<u8>; 4] {
        let mut next = xorshift(3);
        let dict: Vec<u8> = (0..4096 + 16).map(|_| b'a' + (next() % 26) as u8).collect();
        let mut byte = xorshift(!3);
        let mut words = Vec::new();
        while words.len() < 40_000 {
            let (start, len) = (usize::from(byte() as u8) * 16, 3 + byte() as usize % 8);
            words.extend_from_slice(&dict[start..start + len]);
            words.push(b' ');
        }
        words.truncate(40_000);

        let mut byte = xorshift(7);
        let mut recs = Vec::new();
        for r in 0..3000u32 {
            recs.extend_from_slice(&(r * 4).to_le_bytes());
            recs.extend_from_slice(&[0, 0, (r % 7) as u8, byte() as u8 & 3]);
            recs.extend_from_slice(b"rec:");
            recs.push(byte() as u8);
        }

        let mut runs = Vec::new();
        for r in 0..400usize {
            runs.extend(core::iter::repeat_n(b'a' + (r % 3) as u8, 3 + r % 9));
            runs.extend_from_slice(&b"xyzw"[..1 + r % 4]);
        }

        let mut byte = xorshift(0x9E37_79B9_7F4A_7C15);
        let mut field = |len: usize| (0..len).map(|_| byte() as u8).collect::<Vec<u8>>();
        let parts: Vec<_> = (0..48).map(|_| [field(24), field(1), field(40)]).collect();
        let mut gaps = Vec::new();
        for [head, z1, tail] in &parts {
            gaps.extend([&head[..], z1, &field(2), tail].concat());
        }
        gaps.extend(field(32 << 10));
        for [head, z1, tail] in &parts {
            gaps.extend([&head[..], &field(4), head, z1, &field(2), tail].concat());
        }
        [words, recs, runs, gaps]
    }

    /// What `f` returns without key rows and with them, and where the passes that had them
    /// kept them (`KEY_ROW_PASSES`).
    fn without_and_with<T>(mut f: impl FnMut() -> T) -> ([T; 2], [u64; 2]) {
        KEY_ROW_PASSES.set([0; 2]);
        KEY_ROWS.set(false);
        let without = f();
        KEY_ROWS.set(true);
        assert_eq!(KEY_ROW_PASSES.get(), [0; 2]);
        ([without, f()], KEY_ROW_PASSES.get())
    }

    fn node_words(node: OptNode) -> [u32; 6] {
        // SAFETY: an `OptNode` is six `u32` without padding.
        unsafe { core::mem::transmute(node) }
    }

    const REP: [u32; 4] = [1, 4, 8, 16];

    /// `dp_edge_inputs` and a piece of three corpus files, those that are there.
    fn named_inputs() -> Vec<(String, Vec<u8>)> {
        use std::io::{Read, Seek, SeekFrom};
        let edge = dp_edge_inputs().into_iter().enumerate();
        let mut inputs: Vec<_> = edge.map(|(i, src)| (format!("input {i}"), src)).collect();
        let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../corpus");
        for (name, at) in [("mozilla", 20 << 20), ("dickens", 1 << 20), ("nci", 12 << 20)] {
            let Ok(mut file) = std::fs::File::open(corpus.join(name)) else {
                eprintln!("no {name} in {}: not checked", corpus.display());
                continue;
            };
            let mut src = vec![0; 20_000];
            file.seek(SeekFrom::Start(at)).unwrap();
            file.read_exact(&mut src).unwrap();
            inputs.push((name.into(), src));
        }
        inputs
    }

    /// `m_start` and the match words of all of `src`, with the search effort of level 6.
    fn all_matches(src: &[u8]) -> (Vec<u32>, Vec<u32>) {
        let (n, p) = (src.len(), opt_params(6));
        let mut mf = BTMatchFinder::new();
        mf.init(n, p.max_win, p.depth, false);
        let (mut m_start, mut words) = (vec![0], Vec::new());
        let mut found = [Match::default(); 300];
        for pos in 0..n {
            let count = mf.find_matches(src, pos, n, n, p.nice_len, &mut found);
            append_matches(&mut words, &found[..count]);
            m_start.push(words.len() as u32);
        }
        (m_start, words)
    }

    /// The DP entries of a pass over all of `src`, in an array of `nodes` nodes: the prices
    /// and the nodes. Nodes that nothing reached hold leftovers, which nobody reads: `None`.
    fn dp_entries<const K: usize>(
        src: &[u8],
        (m_start, words): (&[u32], &[u32]),
        pm: &PriceModel,
        nodes: usize,
    ) -> (Vec<u32>, Vec<Option<[u32; 6]>>) {
        let n = src.len();
        let mut dp_price = vec![0; (n + 1) * price_stride(K)];
        let mut dp = vec![OptNode::default(); nodes];
        run_dp_pass_mode::<false, true, K>(
            src, 0, n, n, opt_params(6).nice_len, &REP, 0, pm, m_start, words, &mut dp_price, &mut dp,
            &mut OptSearch::new(0, 0), DpStates { slots: K, last_only: false },
        );
        let reached = |j: usize| dp_price[price_idx(K, j / K, j % K)] < DP_INF;
        let nodes = (0..(n + 1) * K).map(|j| reached(j).then(|| node_words(dp[j]))).collect();
        (dp_price, nodes)
    }

    /// The parse of `src` by two passes, the second at prices fitted to the first, over the
    /// windows that arrays of `entries` entries allow: how it ends, and its sequences.
    #[allow(clippy::type_complexity)]
    fn two_pass_parse<const K: usize>(
        src: &[u8],
        (m_start, words): (&[u32], &[u32]),
        pm: &PriceModel,
        entries: usize,
    ) -> ((u32, [u32; 4]), Vec<(u32, u32, u32, u8)>) {
        let n = src.len();
        let mut dp_price = vec![0; entries];
        let mut dp = vec![OptNode::default(); entries];
        let mut seqs = Vec::new();
        let end = run_dp_passes::<false>(
            src, 0, n, n, false, opt_params(6).nice_len, 2, true, &REP, &TableHistory::new(),
            &mut pm.clone(), &mut None, m_start, words, &mut dp_price, &mut dp, &mut seqs,
            &mut OptSearch::new(0, 0), DpStates { slots: K, last_only: false },
        );
        (end, seqs.iter().map(|s| (s.ll, s.ml, s.off(), s.off_type())).collect())
    }

    /// `src` coded as one chunk, with `states` in place of the level's.
    fn coded(src: &[u8], level: i32, states: Option<DpStates>) -> Vec<u8> {
        let mut st = WorkerEncState::for_level(level);
        let WorkerEncState::Opt(opt) = &mut st else { unreachable!() };
        opt.states = states;
        let (mut out, mut tmp) = (Vec::new(), Vec::new());
        compress_chunk_dispatch(src, level, level == 9, &mut out, &mut st, &mut tmp);
        out
    }

    /// Key rows change no DP entry of a pass over a whole block, and no parse of two passes
    /// over windows of several lengths, the second at prices fitted to the first.
    #[test]
    fn key_rows_change_no_dp_entry_and_no_parse() {
        fn check<const K: usize>(input: usize, src: &[u8], matches: (&[u32], &[u32])) {
            let n = src.len();
            let pm = PriceModel::new_default(true);
            // As many nodes as prices, as in the encoder, and none to spare.
            for (own, nodes) in [(n + 1) * price_stride(K), (n + 1) * K].into_iter().enumerate() {
                let ([off, on], passes) =
                    without_and_with(|| dp_entries::<K>(src, matches, &pm, nodes));
                assert!(on == off, "input {input}, {K} states, {nodes} nodes");
                let mut want = [0; 2];
                want[own] = u64::from(K > 1);
                assert_eq!(passes, want, "input {input}, {K} states, {nodes} nodes");
            }

            for entries in if K == 1 { vec![n + 1] } else { vec![n + 1, 777, 2 * (K + 1)] } {
                let ([off, on], passes) =
                    without_and_with(|| two_pass_parse::<K>(src, matches, &pm, entries));
                assert!(on == off, "input {input}, {K} states, {entries} entries");
                assert_eq!((passes[0] > 0, passes[1]), (K > 1, 0));
            }
        }
        for (input, src) in dp_edge_inputs().iter().enumerate() {
            let (m_start, words) = all_matches(src);
            check::<1>(input, src, (&m_start, &words));
            check::<2>(input, src, (&m_start, &words));
            check::<4>(input, src, (&m_start, &words));
        }
    }

    /// Key rows change no byte of a coded chunk, and the encoder's node array always has
    /// room for them.
    #[test]
    fn key_rows_keep_the_coded_bytes() {
        let inputs = dp_edge_inputs();
        // Long runs of one byte make level 9 parse their blocks again (`REPLAY`).
        let mixed = inputs.each_ref().map(|v| [&v[..], &[0; 3000]].concat()).concat();
        for (input, src) in inputs.iter().chain([&mixed]).enumerate() {
            for (level, states) in [
                (6, Some(DpStates { slots: 1, last_only: false })),
                (6, Some(DpStates { slots: 4, last_only: false })),
                (9, None),
                (9, Some(DpStates { slots: 2, last_only: true })),
                (9, Some(DpStates { slots: 4, last_only: true })),
            ] {
                let ([off, on], passes) = without_and_with(|| coded(src, level, states));
                let ctx = format!("input {input}, level {level}, {states:?}, passes {passes:?}");
                assert!(on == off, "{ctx}");
                assert_eq!(passes[1], 0, "{ctx}");
                assert!(states.is_none_or(|s| (passes[0] > 0) == (s.slots > 1)), "{ctx}");
            }
        }
    }

    /// Both forms of `adv_within` compare `delta` with the greatest difference of two rows,
    /// whichever class holds it, up to the ends of every type involved.
    #[test]
    fn adv_within_is_exact_in_every_class() {
        fn check(b: [u16; 12], t: [u16; 12]) {
            let adv = (0..12).map(|m| i64::from(b[m]) - i64::from(t[m])).max().unwrap();
            let limit = adv.max(0) as u32;
            let next_to_limit = [limit.saturating_sub(1), limit, limit + 1];
            for delta in next_to_limit.into_iter().chain([0, 0x7FFF, 0x8000, 0xFFFF, 0x1_0000, u32::MAX]) {
                for vec in [false, true] {
                    VEC_ADV.set(vec);
                    let got = adv_within(&b, &t, delta);
                    assert_eq!(got, i64::from(delta) >= adv, "{b:?}, {t:?}, {delta}, vector {vec}");
                }
            }
        }
        // One class cheaper, next to classes that are as dear or dearer.
        for (m, others) in (0..12).flat_map(|m| [0, 1, u16::MAX].map(|others| (m, others))) {
            for adv in [1, 2, 0xFF, 0x100, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF] {
                let (mut b, mut t) = ([0; 12], [others; 12]);
                (b[m], t[m]) = (u16::MAX, u16::MAX - adv);
                check(b, t);
            }
        }
        let mut next = xorshift(0xADD5);
        for round in 0..30_000 {
            let span = [3, 1000, 1 << 16][round % 3];
            let [b, t] = [(); 2].map(|()| [(); 12].map(|()| (next() % span) as u16));
            check(b, t);
        }
    }

    /// With the vector form of `adv_within` the parser skips what it skips with the scalar one,
    /// for the same DP entries, parses and coded bytes. Prices in a few coarse steps make ties.
    #[test]
    fn vector_adv_within_skips_the_same_matches() {
        /// What `f` returns with the scalar form and with the vector form, each with the
        /// events the passes counted (`DpCounts`), and the repeat matches skipped.
        fn scalar_and_vector<T>(mut f: impl FnMut() -> T) -> ([(T, String); 2], u64) {
            let mut skips = 0;
            let both = [false, true].map(|vec| {
                VEC_ADV.set(vec);
                enc_prof::start();
                let out = f();
                let counts = enc_prof::take().dp;
                skips = counts.sec_skips;
                (out, format!("{counts:?}"))
            });
            (both, skips)
        }
        fn check<const K: usize>(ctx: &str, src: &[u8], matches: (&[u32], &[u32]), pm: &PriceModel) -> u64 {
            let n = src.len();
            let ([scalar, vector], skips) =
                scalar_and_vector(|| dp_entries::<K>(src, matches, pm, (n + 1) * price_stride(K)));
            assert_eq!(scalar.1, vector.1, "{ctx}, {K} states");
            assert!(scalar.0 == vector.0, "DP entries: {ctx}, {K} states");
            let ([scalar, vector], _) =
                scalar_and_vector(|| two_pass_parse::<K>(src, matches, pm, n + 1));
            assert_eq!(scalar.1, vector.1, "two passes: {ctx}, {K} states");
            assert!(scalar.0 == vector.0, "parse: {ctx}, {K} states");
            skips
        }
        let level = PriceModel::new_default(true);
        let mut coarse = level.clone();
        let mut next = xorshift(0xC0A5);
        coarse.tok_ctx_mode = 1;
        for price in coarse.tok_dp.as_flattened_mut().as_flattened_mut().as_flattened_mut() {
            *price = (3 + next() % 4) as u16 * PRICE_SCALE as u16;
        }

        let inputs = named_inputs();
        for (name, src) in &inputs {
            let (m_start, words) = all_matches(src);
            let mut skips = [0; 2];
            for (prices, pm) in [("level", &level), ("coarse", &coarse)] {
                let (ctx, matches) = (format!("{name}, {prices} prices"), (&m_start[..], &words[..]));
                skips[0] += check::<2>(&ctx, src, matches, pm);
                skips[1] += check::<4>(&ctx, src, matches, pm);
            }
            // Or the comparison proves nothing.
            assert!(skips.iter().all(|&n| n > 0), "{name}: repeat matches skipped {skips:?}");
        }
        let all = inputs.iter().map(|(_, src)| &src[..src.len().min(10_000)]).collect::<Vec<_>>().concat();
        for slots in [2, 4] {
            let states = Some(DpStates { slots, last_only: true });
            let ([scalar, vector], skips) = scalar_and_vector(|| coded(&all, 9, states));
            assert!(scalar == vector && skips > 0, "coded bytes, {slots} states, {skips} skips");
        }
    }

    /// Offers with many equal prices and `rep0`, to positions full of leftovers: the same
    /// slots filled with key rows and without, and by the vector and the scalar row code.
    #[test]
    fn random_offers_fill_the_same_slots_with_key_rows() {
        const POSITIONS: usize = 3;
        fn check<const K: usize>() {
            let mut next = xorshift(0x9E37 + K as u64);
            // Offers refused, and kept in an empty slot, that of their `rep0`, the dearest.
            let mut seen = [0; 4];
            for round in 0..600 {
                let lowest = [0, 1000, (1 << 31) - 20, DP_INF - 30][round % 4];
                let mut price = vec![DP_INF; POSITIONS * price_stride(K)];
                let mut nodes: Vec<_> = (0..POSITIONS * K)
                    .map(|_| OptNode::literal([next() % 6, 0, 0, 0], 0, 0))
                    .collect();
                let mut keys: Vec<_> = nodes.iter().map(|_| next() % 6).collect();
                let (mut scan_price, mut scan_nodes) = (price.clone(), nodes.clone());
                for _ in 0..next() % 60 {
                    let (pos, np, rep0) =
                        (next() as usize % POSITIONS, lowest + next() % 40, next() % 6);
                    let node = OptNode::matched([rep0, next(), 0, 0], 1 + next() % 9, 0, 0, 0);

                    let at = price_idx(K, pos, 0);
                    let dearest = price[at - 1];
                    let row: [u32; K] = price[at..at + K].try_into().unwrap();
                    let key_row: [u32; K] = keys[pos * K..][..K].try_into().unwrap();
                    let slot = slot_rows_scalar::offer_slot(&row, &key_row, dearest, np, rep0);
                    assert_eq!(slot_rows::offer_slot(&row, &key_row, dearest, np, rep0), slot);
                    if let Some(s) = slot {
                        let (mut a, mut b) = ((row, key_row), (row, key_row));
                        assert_eq!(
                            slot_rows::fill_slot(&mut a.0, &mut a.1, s, np, rep0),
                            slot_rows_scalar::fill_slot(&mut b.0, &mut b.1, s, np, rep0),
                        );
                        assert_eq!(a, b);
                    }
                    seen[match slot {
                        None => 0,
                        Some(s) if row[s] == DP_INF => 1,
                        Some(s) if key_row[s] == rep0 => 2,
                        Some(_) => 3,
                    }] += 1;

                    let mut dp = DpNodes { nodes: &mut nodes, keys: &mut keys };
                    let mut scan_dp = DpNodes { nodes: &mut scan_nodes, keys: &mut [] };
                    // SAFETY: the arrays hold `POSITIONS > pos` positions.
                    unsafe {
                        relax_state::<K>(&mut price, &mut dp, pos, np, rep0, || node);
                        relax_state::<K>(&mut scan_price, &mut scan_dp, pos, np, rep0, || node);
                    }
                    assert_eq!(price, scan_price);
                    for (j, (&node, &scan_node)) in nodes.iter().zip(&scan_nodes).enumerate() {
                        assert_eq!(node_words(node), node_words(scan_node));
                        let filled = price[price_idx(K, j / K, j % K)] < DP_INF;
                        assert!(!filled || keys[j] == node.rep[0]);
                    }
                }
            }
            assert!(seen.iter().all(|&n| n > 500), "{K} slots: offers seen {seen:?}");
        }
        check::<2>();
        check::<4>();
    }

    /// The nodes a window of `run_dp_windows` leaves unused have room for its key rows, in
    /// blocks of every length. The longest window leaves the fewest.
    #[test]
    fn key_rows_fit_behind_every_window() {
        fn check<const K: usize>(dp: &mut [OptNode], positions: usize) {
            let ctx = format_args!("{K} states, {positions} positions, {} entries", dp.len());
            let mut own = Vec::new();
            let rows = DpNodes::<K>::new(dp, positions, &mut own);
            let got = (rows.nodes.len(), rows.keys.len(), rows.keys.as_ptr().align_offset(16));
            assert_eq!(got, (positions * K, positions * K, 0), "{ctx}");
            assert!(own.is_empty(), "{ctx}");
        }
        // Both arrays hold one entry more than the block has positions, and `run_dp_passes`
        // keeps several states from two price rows on.
        let mut dp = vec![OptNode::default(); MAX_BLOCK + 1];
        for entries in 2 * price_stride(2)..=dp.len() {
            check::<2>(&mut dp[..entries], max_window(entries, entries, 2) + 1);
            if entries >= 2 * price_stride(4) {
                check::<4>(&mut dp[..entries], max_window(entries, entries, 4) + 1);
            }
        }
        for entries in 2 * price_stride(4)..400 {
            for positions in 2..=max_window(entries, entries, 2) + 1 {
                check::<2>(&mut dp[..entries], positions);
            }
            for positions in 2..=max_window(entries, entries, 4) + 1 {
                check::<4>(&mut dp[..entries], positions);
            }
        }
    }

    /// Words are handed out up to the last one that fits, wherever the nodes start.
    #[test]
    fn spare_words_stay_inside_the_nodes() {
        #[repr(C, align(16))]
        struct Shifted<const PAD: usize>([u32; PAD], [OptNode; 5]);
        fn check<const PAD: usize>() {
            let mut buf = Shifted([0; PAD], [OptNode::default(); 5]);
            let skip = (4 - PAD) % 4;
            for count in 0..=5 {
                let spare = &mut buf.1[..count];
                let range = spare.as_ptr_range();
                let room = (6 * count).saturating_sub(skip);
                if count > 0 {
                    let words = spare_words(spare, room).unwrap();
                    words.fill(count as u32);
                    let got = words.as_ptr_range();
                    assert_eq!((got.start.align_offset(16), got.end), (0, range.end.cast()));
                    assert!(got.start >= range.start.cast());
                }
                assert!(spare_words(spare, room + 1).is_none());
            }
            assert_eq!(node_words(buf.1[4]), [5; 6]);
        }
        check::<0>();
        check::<1>();
        check::<2>();
        check::<3>();
    }
}
