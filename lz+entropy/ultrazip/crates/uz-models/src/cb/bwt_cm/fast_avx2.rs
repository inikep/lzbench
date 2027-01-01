//! The fast coder (levels 5 to 7) for CPUs with AVX2.
//!
//! It computes the same integers as the scalar loops of `bwt_cm.rs`, which the format depends on.
//!
//! The encoder knows all the symbols. So it takes some hundred runs at a time through four steps:
//! it finds the runs and the places of their symbols in the move-to-front list, models the ends of
//! the runs and the eight bits of each symbol, models the lengths of the runs, and codes all these
//! bits in order. The steps with the long chains of operations have no branches to guess that way.
//! The eight bits of a symbol use separate probabilities, mixers and APM rows, and the frequency
//! tree only changes after the last one: they are modelled at once. The decoder goes bit by bit.

use core::arch::x86_64::*;
use std::hint::select_unpredictable;

use super::super::qlfc::{
    Apm, BinDec, BinEnc, LogitTables, Mix4, Prob15, adapt15, ilog2, logit_tables, quant_rank, quant_run, scan_run_avx2,
};
use super::ultra_avx2::prob15x8;
use super::{ExpTree, FastBwtCmModel, RECIP_TABLE, code_run, fast_prob15, model_run_length, mtf_bitplanes32_avx2, mtf_qrank};

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Lanes<T>(T);

/// Runs that go through the steps together.
const RUNS: usize = 256;
/// A batch ends with the run that brings it to this many bits.
const BATCH_BITS: usize = 16 * RUNS;
/// Bits of the longest run with its symbol: one says that it is not empty, 30 how many its length
/// has, 30 are those of the length, and eight those of the symbol.
const RUN_BITS: usize = 1 + 30 + 30 + 8;

/// A run of the symbol before it, maybe an empty one, and the symbol that ends it.
#[derive(Clone, Copy)]
#[repr(C)]
struct Run {
    /// Place in [`FastBwtCmModel::mtf_hint`] for each bit of the symbol.
    hints: [u16; 8],
    len: u32,
    /// Where its bits start, and those of the symbol.
    at: u16,
    symbol_at: u16,
    /// The symbol it repeats, the one before that, and the one that ends it.
    c1: u8,
    m1: u8,
    target: u8,
    /// [`quant_run`] of the run before and of this one, [`quant_rank`] of the symbol before.
    prev_run_q: u8,
    run_q: u8,
    prev_rank_q: u8,
    /// A 1 for each of the last four runs that was not empty, the last one lowest.
    rep_hist: u8,
    /// How many of their first bits `m1` and `target` share.
    alike: u8,
}

struct Batch {
    runs: [Run; RUNS],
    /// The runs that are not empty.
    repeats: [u16; RUNS],
    /// The bits to code, each below twice its probability of a 1.
    bits: [u16; BATCH_BITS + RUN_BITS],
}

/// How many runs a batch has, how many of them are not empty, and their bits.
struct Filled {
    runs: usize,
    repeats: usize,
    bits: usize,
}

/// What goes on from one run to the next.
struct State {
    /// The next byte.
    i: usize,
    run_q: usize,
    rank_q: usize,
    rep_hist: u32,
    /// The run at the end of the input, which no symbol ends.
    last_run: u32,
}

/// The tables of [`FastBwtCmModel`] for the bits of a symbol, as vectors take them. The encoder has
/// these in place of its own ones.
struct Tables {
    o1: SymbolProbs,
    skip1: SymbolProbs,
    /// `mtf_hint` and the cells of `nr_apm`, in 32 bits: a gather then reads just what a store wrote.
    hints: [u32; 1024],
    apm: [[u32; 33]; 64],
    /// `nr_mix`, by [`Run::run_q`] and by whether the symbol may still be `m1`: a vector has the
    /// weight of one input for the eight bits.
    mixers: [[[Lanes<[i32; 8]>; 4]; 2]; 4],
}

impl Tables {
    fn new() -> Box<Self> {
        Box::new(Self {
            o1: SymbolProbs::new(),
            skip1: SymbolProbs::new(),
            hints: [u32::from(Prob15::default().p); 1024],
            apm: Apm::<64>::new().t.map(|row| row.map(u32::from)),
            mixers: [[Mix4::default().w.map(|w| Lanes([w; 8])); 2]; 4],
        })
    }
}

/// Probabilities of the nodes `1..16` of a tree of four bits, a root at 1: a node `n` is above
/// `2 * n` and `2 * n + 1`.
type Nodes = Lanes<[u16; 16]>;

/// Probabilities of the eight bits of a symbol in 256 contexts: one tree for the high four, and one
/// after each of these for the low four. A vector holds a whole tree.
struct SymbolProbs {
    high: Box<[Nodes; 256]>,
    /// By the high four bits as well.
    low: Box<[[Nodes; 16]; 256]>,
}

impl SymbolProbs {
    fn new() -> Self {
        let nodes = Lanes([Prob15::default().p; 16]);
        let low = vec![[nodes; 16]; 256].into_boxed_slice().try_into();
        Self { high: Box::new([nodes; 256]), low: low.ok().expect("256 contexts") }
    }
}

/// The nodes of a tree of four bits above given ones.
#[repr(C, align(32))]
struct Path {
    /// For each half of the tree, brings its nodes above a bit to the word of this bit, and clears
    /// the other words.
    pick: [u8; 32],
    /// All ones for the nodes above a bit.
    on: [u16; 16],
    /// `2^15` for the nodes above a 1.
    goal: [u16; 16],
}

/// By the four bits.
const PATHS: [Path; 16] = {
    let mut t = [const { Path { pick: [0x80; 32], on: [0; 16], goal: [0; 16] } }; 16];
    let mut i = 0;
    while i < 64 {
        let (bits, k) = (i / 4, i % 4);
        let node = (16 | bits) >> (4 - k);
        let word = node / 8 * 8 + k;
        t[bits].pick[2 * word] = (node % 8 * 2) as u8;
        t[bits].pick[2 * word + 1] = (node % 8 * 2 + 1) as u8;
        t[bits].on[node] = u16::MAX;
        t[bits].goal[node] = ((bits >> (3 - k) & 1) << 15) as u16;
        i += 1;
    }
    t
};

/// All ones for each bit `k` of a symbol up to [`Run::alike`]: it may still be `m1`.
const ALIKE: [Lanes<[i32; 8]>; 9] = {
    let mut t = [const { Lanes([0; 8]) }; 9];
    let mut i = 0;
    while i < 72 {
        t[i / 8].0[i % 8] = -((i % 8 <= i / 8) as i32);
        i += 1;
    }
    t
};

type Coded = (Lanes<[i32; 8]>, Lanes<[i16; 16]>);

/// All ones for the bits of a symbol that are coded, by whether the last one is not, and the same
/// for the nodes of its lower tree.
const CODED: [Coded; 2] = [
    (Lanes([-1; 8]), Lanes([-1; 16])),
    (Lanes([-1, -1, -1, -1, -1, -1, -1, 0]), Lanes([-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0])),
];

/// A move-to-front list with its first 32 symbols in a register: a load of them all would wait for
/// the narrower stores before it.
struct Front<'a> {
    top: __m256i,
    /// The list, whose first 32 symbols are old ones.
    list: &'a mut [u8; 256],
}

impl<'a> Front<'a> {
    #[target_feature(enable = "avx2")]
    #[inline]
    fn new(list: &'a mut [u8; 256]) -> Self {
        // SAFETY: the list has 32 bytes and more.
        Self { top: unsafe { _mm256_loadu_si256(list.as_ptr().cast()) }, list }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store(self) {
        // SAFETY: the list has 32 bytes and more.
        unsafe { _mm256_storeu_si256(self.list.as_mut_ptr().cast(), self.top) }
    }

    /// The symbols from the second to the 33rd.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn behind_first(&self) -> __m256i {
        let next = _mm256_permute2x128_si256::<0x21>(self.top, _mm256_set1_epi8(self.list[32] as i8));
        _mm256_alignr_epi8::<1>(next, self.top)
    }

    /// Moves `symbol` to the front. Returns the place it had.
    #[target_feature(enable = "avx2,bmi1")]
    #[inline]
    fn take(&mut self, symbol: u8) -> usize {
        /// From `31 - place` on, zeros for the places up to that one.
        const KEEP: [u8; 63] = {
            let mut t = [0xFF; 63];
            let mut i = 0;
            while i < 32 {
                t[i] = 0;
                i += 1;
            }
            t
        };
        let all = _mm256_set1_epi8(symbol as i8);
        let found = _mm256_movemask_epi8(_mm256_cmpeq_epi8(self.top, all)) as u32;
        let below = _mm256_permute2x128_si256::<0x02>(self.top, all);
        let moved = _mm256_alignr_epi8::<15>(self.top, below);
        if found == 0 {
            return self.take_far(moved, symbol);
        }
        let place = found.trailing_zeros() as usize;
        // SAFETY: `place` is below 32, so the 32 bytes end in the table.
        let keep = unsafe { _mm256_loadu_si256(KEEP.as_ptr().add(31 - place).cast()) };
        self.top = _mm256_blendv_epi8(moved, self.top, keep);
        place
    }

    /// [`Self::take`] for a symbol behind the first 32, which come to be `moved`.
    #[cold]
    #[target_feature(enable = "avx2")]
    fn take_far(&mut self, moved: __m256i, symbol: u8) -> usize {
        let place = 32 + self.list[32..].iter().position(|&s| s == symbol).unwrap_or(223);
        self.list.copy_within(32..place, 33);
        self.list[32] = _mm256_extract_epi8::<31>(self.top) as u8;
        self.top = moved;
        place
    }
}

/// Places in `mtf_hint` for the eight bits of `target`, from the 32 `symbols` behind the first of
/// the move-to-front list.
///
/// At bit `k`, some of them have the bits of `target` before it. The place tells how far in front
/// the first one of these with a 0 is, and the first one with a 1, in the seven groups of
/// [`mtf_qrank`]. Both are found for all bits at once.
#[target_feature(enable = "avx2")]
#[inline]
fn hint_places(symbols: __m256i, target: u8, rflag: usize) -> __m128i {
    let both = |t: __m128i| _mm256_broadcastsi128_si256(t);
    // The highest bit in which a symbol differs from the target, and all the bits below.
    let differ = _mm256_xor_si256(symbols, _mm256_set1_epi8(target as i8));
    let nibble = _mm256_set1_epi8(15);
    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(differ), nibble);
    let low = _mm256_and_si256(differ, nibble);
    let of_high = both(_mm_setr_epi8(0, 31, 63, 63, 127, 127, 127, 127, -1, -1, -1, -1, -1, -1, -1, -1));
    let of_low = both(_mm_setr_epi8(0, 1, 3, 3, 7, 7, 7, 7, 15, 15, 15, 15, 15, 15, 15, 15));
    let fill = _mm256_or_si256(_mm256_shuffle_epi8(of_high, high), _mm256_shuffle_epi8(of_low, low));
    // Bit `7 - k` says that a symbol leaves the target at `k`, and that it does so later or never.
    let leaves = _mm256_andnot_si256(_mm256_and_si256(_mm256_srli_epi16::<1>(fill), _mm256_set1_epi8(127)), fill);
    let stays = _mm256_xor_si256(fill, _mm256_set1_epi8(-1));
    let near = _mm256_permute2x128_si256::<0x20>(leaves, stays);
    let far = _mm256_permute2x128_si256::<0x31>(leaves, stays);

    // Byte `g` takes these bits from all symbols of group `g`.
    let part = |t: __m128i| _mm256_shuffle_epi8(near, both(t));
    let a = part(_mm_setr_epi8(0, 1, 2, 3, 5, 8, 14, -1, -1, -1, -1, 4, 6, 9, 15, -1));
    let b = part(_mm_setr_epi8(-1, -1, -1, -1, 7, 10, -1, -1, -1, -1, -1, -1, -1, 11, -1, -1));
    let c = part(_mm_setr_epi8(-1, -1, -1, -1, -1, 12, -1, -1, -1, -1, -1, -1, -1, 13, -1, -1));
    let groups = _mm256_or_si256(_mm256_or_si256(a, b), c);
    let groups = _mm256_or_si256(groups, _mm256_srli_si256::<8>(groups));
    let far = _mm256_or_si256(far, _mm256_srli_si256::<8>(far));
    let far = _mm256_or_si256(far, _mm256_srli_epi64::<32>(far));
    let far = _mm256_or_si256(far, _mm256_srli_epi64::<16>(far));
    let far = _mm256_or_si256(far, _mm256_slli_epi64::<8>(far));
    let last = _mm256_and_si256(_mm256_slli_epi64::<40>(far), _mm256_set1_epi64x(0xFF << 48));
    // Then from the groups before as well.
    let groups = _mm256_or_si256(groups, last);
    let groups = _mm256_or_si256(groups, _mm256_slli_epi64::<8>(groups));
    let groups = _mm256_or_si256(groups, _mm256_slli_epi64::<16>(groups));
    let groups = _mm256_or_si256(groups, _mm256_slli_epi64::<32>(groups));

    // The number of the first group with a bit is that of the groups without it.
    const EACH_BIT: i64 = 0x0102_0408_1020_4080;
    const ONES: i64 = 0x0101_0101_0101_0101;
    let without = |g0: i64, g1: i64| {
        let bytes = _mm256_shuffle_epi8(groups, both(_mm_set_epi64x(g1 * ONES, g0 * ONES)));
        _mm256_cmpeq_epi8(_mm256_and_si256(bytes, _mm256_set1_epi64x(EACH_BIT)), _mm256_setzero_si256())
    };
    let last = _mm256_srli_si256::<8>(without(6, 6));
    let sum = _mm256_add_epi8(_mm256_add_epi8(without(0, 1), without(2, 3)), _mm256_add_epi8(without(4, 5), last));
    let first = _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(sum, _mm256_srli_si256::<8>(sum)));
    let (leaves, stays) = (_mm256_castsi256_si128(first), _mm256_extracti128_si256::<1>(first));
    let bit = _mm_set1_epi64x(EACH_BIT);
    let ones = _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8(target as i8), bit), bit);
    let pairs = _mm_unpacklo_epi8(_mm_blendv_epi8(stays, leaves, ones), _mm_blendv_epi8(leaves, stays, ones));
    let place = _mm_maddubs_epi16(_mm_set1_epi16(16 << 8 | 128), pairs);
    let k = _mm_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14);
    _mm_add_epi16(place, _mm_add_epi16(k, _mm_set1_epi16(rflag as i16)))
}

/// Finds the next runs of `l` and all that the model asks of them.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn parse(l: &[u8], s: &mut State, mtf: &mut [u8; 256], b: &mut Batch) -> Filled {
    let n = l.len();
    let mut front = Front::new(mtf);
    let mut c1 = l[s.i - 1];
    let mut f = Filled { runs: 0, repeats: 0, bits: 0 };
    while f.runs < RUNS && f.bits < BATCH_BITS && s.i < n {
        // SAFETY: `l` has `n` bytes, and `i` is below.
        let len = unsafe { scan_run_avx2(l.as_ptr(), s.i, n.min(s.i.saturating_add(0x7FFF_FFFF)), c1) };
        s.i += len as usize;
        let Some(&target) = l.get(s.i) else {
            s.last_run = len;
            break;
        };
        s.i += 1;
        let repeats = usize::from(len > 0);
        let run_q = quant_run(len);
        let length_bits = if len == 0 { 0 } else { 2 * ilog2(len).min(30) + usize::from(len < 1 << 30) };
        let symbols = front.behind_first();
        let m1 = _mm256_extract_epi8::<0>(symbols) as u8;
        let hints = hint_places(symbols, target, repeats);
        let run = &mut b.runs[f.runs];
        // SAFETY: 16 bytes for 16.
        unsafe { _mm_storeu_si128(run.hints.as_mut_ptr().cast(), hints) };
        run.len = len;
        run.at = f.bits as u16;
        run.symbol_at = (f.bits + 1 + length_bits) as u16;
        run.c1 = c1;
        run.m1 = m1;
        run.target = target;
        run.prev_run_q = s.run_q as u8;
        run.run_q = run_q as u8;
        run.prev_rank_q = s.rank_q as u8;
        run.rep_hist = s.rep_hist as u8 & 15;
        run.alike = (m1 ^ target).leading_zeros() as u8;
        b.repeats[f.repeats] = f.runs as u16;
        f.repeats += repeats;
        f.runs += 1;
        // When all the other bits match `c1`, the last one is not coded.
        f.bits += 1 + length_bits + if (c1 ^ target) < 2 { 7 } else { 8 };
        s.rep_hist = s.rep_hist << 1 | repeats as u32;
        s.run_q = run_q;
        s.rank_q = quant_rank(front.take(target));
        c1 = target;
    }
    front.store();
    f
}

/// Models whether each run is empty, and its symbol. Trains all but `m.mtf` and what
/// [`model_run_length`] does.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn model_runs(
    m: &mut FastBwtCmModel,
    t: &mut Tables,
    lt: &LogitTables,
    runs: &[Run],
    bits: &mut [u16; BATCH_BITS + RUN_BITS],
) {
    for run in runs {
        model_repeat(m, lt, run, bits);
        if run.len > 0 {
            m.et_fast.add(run.c1, run.len.min(6));
        }
        model_symbol(&m.et_fast, t, lt, run, bits);
        m.et_fast.add(run.target, 1);
    }
}

/// Models whether `run` is empty.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn model_repeat(m: &mut FastBwtCmModel, lt: &LogitTables, run: &Run, bits: &mut [u16; BATCH_BITS + RUN_BITS]) {
    let bit = i32::from(run.len > 0);
    let c1 = usize::from(run.c1);
    let (run_q, rank_q) = (usize::from(run.prev_run_q & 3), usize::from(run.prev_rank_q & 7));
    let hist = usize::from(run.rep_hist & 15);
    let p1 = &mut m.rep_sym[c1][run_q];
    let p2 = &mut m.rep_loc[rank_q][run_q][hist];
    let p3 = &mut m.rep_pair[c1 << 8 | usize::from(run.m1)];
    let x0 = lt.stretch15(m.et_fast.prob_sym15(run.c1, &RECIP_TABLE));
    let [x1, x2, x3] = [p1.get(), p2.get(), p3.get()].map(|p| lt.stretch15(p));
    let mx = &mut m.rep_mix[run_q << 2 | rank_q.min(3)];
    let pos = (mx.mix(x0, x1, x2, x3) + 2048) as usize & 4095;
    let mix = u32::from(lt.squash_tab[pos]);
    let row = &mut m.rep_apm.t[run_q << 3 | hist & 7];
    let frac = pos as u32 & 127;
    let refined = (u32::from(row[pos >> 7]) * (128 - frac) + u32::from(row[(pos >> 7) + 1]) * frac) >> 7;
    let p = (mix + refined * 3) >> 2;
    bits[usize::from(run.at)] = (p << 1) as u16 | bit as u16;
    mx.upd::<true>(x0, x1, x2, x3, bit, mix, 19);
    let near = &mut row[(pos + 64) >> 7];
    *near = adapt15(*near, bit, 5);
    p1.upd(bit, 5);
    p2.upd(bit, 4);
    p3.upd(bit, 4);
}

/// Models the eight bits of the symbol behind `run`. The last one trains nothing when it is not
/// coded, but always gets its place in `bits`: what comes next writes over it.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
fn model_symbol(
    tree: &ExpTree,
    t: &mut Tables,
    lt: &LogitTables,
    run: &Run,
    bits: &mut [u16; BATCH_BITS + RUN_BITS],
) {
    let (c1, target) = (run.c1, run.target);
    let bit_values = _mm256_setr_epi32(128, 64, 32, 16, 8, 4, 2, 1);
    let bits_of = |v: u8| _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(v as i32), bit_values), bit_values);
    let ones = bits_of(target);
    let (coded, coded_nodes) = &CODED[usize::from((c1 ^ target) < 2)];
    let coded = load(&coded.0);
    let index = |i: __m256i| _mm256_srli_epi32::<3>(i);

    // ---- Probabilities of the frequency tree ----
    let path = 256 | target as usize;
    // SAFETY: a node is `path >> 1..=8`, in `1..256`: its children `2 * node` and `2 * node + 1` are
    // in the 512 entries of the tree.
    let kids = |k: usize| unsafe { (tree.t.as_ptr() as *const i64).add(path >> (8 - k)).read_unaligned() };
    let a = _mm256_castsi256_ps(_mm256_setr_epi64x(kids(0), kids(1), kids(4), kids(5)));
    let b = _mm256_castsi256_ps(_mm256_setr_epi64x(kids(2), kids(3), kids(6), kids(7)));
    let w0 = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b));
    let w1 = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(a, b));
    // While the earlier bits match `c1`, its count leaves the child it is under.
    let earlier = _mm256_srlv_epi32(_mm256_set1_epi32((c1 ^ target) as i32), _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1));
    let drop = _mm256_and_si256(
        _mm256_cmpeq_epi32(earlier, _mm256_setzero_si256()),
        _mm256_set1_epi32(tree.leaf(c1) as i32),
    );
    let all = _mm256_sub_epi32(_mm256_add_epi32(w0, w1), drop);
    let w1 = _mm256_sub_epi32(w1, _mm256_and_si256(bits_of(c1), drop));
    let shift = _mm256_add_epi32(_mm256_set1_epi32(tree.smooth_shift), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    let sm = _mm256_add_epi32(_mm256_srlv_epi32(_mm256_set1_epi32(tree.inc as i32), shift), _mm256_set1_epi32(1));
    let p0 = prob15x8(_mm256_add_epi32(w1, sm), _mm256_add_epi32(all, _mm256_add_epi32(sm, sm)));

    // ---- Probabilities of the contexts ----
    let high = usize::from(target >> 4);
    let paths = [&PATHS[high], &PATHS[usize::from(target & 15)]];
    let o1 = [&mut t.o1.high[usize::from(c1)].0, &mut t.o1.low[usize::from(c1)][high].0];
    let skip1 = [&mut t.skip1.high[usize::from(run.m1)].0, &mut t.skip1.low[usize::from(run.m1)][high].0];
    let on_path = |trees: &[&mut [u16; 16]; 2]| {
        let [a, b] = [0, 1].map(|i| _mm256_shuffle_epi8(load(trees[i]), load(&paths[i].pick)));
        let halves = _mm256_unpacklo_epi64(a, b);
        let p = _mm_or_si128(_mm256_castsi256_si128(halves), _mm256_extracti128_si256::<1>(halves));
        _mm256_cvtepu16_epi32(p)
    };
    let hint_at = _mm256_cvtepu16_epi32(_mm_and_si128(load_half(&run.hints), _mm_set1_epi16(1023)));
    let hints = t.hints.as_mut_ptr();
    // SAFETY: a place is below 1024, as many as there are.
    let p3 = unsafe { _mm256_i32gather_epi32::<4>(hints.cast(), hint_at) };
    let x = [p0, on_path(&o1), on_path(&skip1), p3].map(|p| stretch15x8(lt, index(p)));

    // ---- Mixers ----
    let run_q = usize::from(run.run_q & 3);
    let alike = load(&ALIKE[usize::from(run.alike)].0);
    let [apart, same] = &mut t.mixers[run_q];
    let w: [__m256i; 4] = core::array::from_fn(|j| _mm256_blendv_epi8(load(&apart[j].0), load(&same[j].0), alike));
    let y = |j: usize| _mm256_mullo_epi32(x[j], w[j]);
    let sum = _mm256_add_epi32(_mm256_add_epi32(y(0), y(1)), _mm256_add_epi32(y(2), y(3)));
    let logit = _mm256_srai_epi32::<10>(sum);
    let logit = _mm256_max_epi32(_mm256_min_epi32(logit, _mm256_set1_epi32(2047)), _mm256_set1_epi32(-2047));
    let pos = _mm256_add_epi32(logit, _mm256_set1_epi32(2048));
    let mix = squash15x8(lt, pos);

    // ---- APM: rows `k << 3 | run_q << 1 | alike` of 33 cells ----
    let row = _mm256_add_epi32(
        _mm256_setr_epi32(0, 264, 528, 792, 1056, 1320, 1584, 1848),
        _mm256_add_epi32(_mm256_set1_epi32(66 * run_q as i32), _mm256_and_si256(alike, _mm256_set1_epi32(33))),
    );
    let cells = t.apm.as_mut_ptr() as *mut u32;
    let cell = _mm256_add_epi32(row, _mm256_srli_epi32::<7>(pos));
    // SAFETY: the row is below 64, and `pos` in `1..4096`: `pos >> 7` and the next are in the row.
    let (lower, upper) = unsafe {
        (_mm256_i32gather_epi32::<4>(cells.cast(), cell), _mm256_i32gather_epi32::<4>(cells.add(1).cast(), cell))
    };
    let frac = _mm256_and_si256(pos, _mm256_set1_epi32(127));
    let near = _mm256_sub_epi32(_mm256_set1_epi32(128), frac);
    let refined = _mm256_madd_epi16(
        _mm256_or_si256(lower, _mm256_slli_epi32::<16>(upper)),
        _mm256_or_si256(near, _mm256_slli_epi32::<16>(frac)),
    );
    let refined = _mm256_srli_epi32::<7>(refined);
    let p = _mm256_add_epi32(mix, _mm256_add_epi32(refined, _mm256_slli_epi32::<1>(refined)));
    // `ones` is -1 for a 1.
    let p = _mm256_sub_epi32(_mm256_slli_epi32::<1>(_mm256_srli_epi32::<2>(p)), ones);
    let p = _mm_packus_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
    let place = &mut bits[usize::from(run.symbol_at)..][..8];
    // SAFETY: 16 bytes for 16.
    unsafe { _mm_storeu_si128(place.as_mut_ptr().cast(), p) };

    // ---- Training of the mixers: `w += (error * x + 2^18) >> 19`, 0 where nothing is coded ----
    let goal = _mm256_and_si256(ones, _mm256_set1_epi32(1 << 15));
    // The error and the inputs fit 16 bits. A clear high half makes `vpmaddwd` one product.
    let error = _mm256_and_si256(_mm256_and_si256(_mm256_sub_epi32(goal, mix), coded), _mm256_set1_epi32(0xFFFF));
    for j in 0..4 {
        let step = _mm256_add_epi32(_mm256_madd_epi16(x[j], error), _mm256_set1_epi32(1 << 18));
        let step = _mm256_srai_epi32::<19>(step);
        let (new_apart, new_same) = (
            _mm256_add_epi32(load(&apart[j].0), _mm256_andnot_si256(alike, step)),
            _mm256_add_epi32(load(&same[j].0), _mm256_and_si256(alike, step)),
        );
        store(&mut apart[j].0, new_apart);
        store(&mut same[j].0, new_same);
    }

    // ---- Training of the probabilities: `adapt15` ----
    // `(goal - p) >> rate` is the high half of a product.
    let on = [load(&paths[0].on), _mm256_and_si256(load(&paths[1].on), load(&coded_nodes.0))];
    for (trees, rate) in [(o1, 1 << 13), (skip1, 1 << 12)] {
        for (i, tree) in trees.into_iter().enumerate() {
            let old = load(tree);
            let step = _mm256_mulhi_epi16(
                _mm256_sub_epi16(load(&paths[i].goal), old),
                _mm256_and_si256(on[i], _mm256_set1_epi16(rate)),
            );
            store(tree, _mm256_max_epi16(_mm256_add_epi16(old, step), _mm256_set1_epi16(1)));
        }
    }
    let gap = _mm256_and_si256(_mm256_sub_epi32(goal, p3), coded);
    let new = _mm256_add_epi32(p3, _mm256_srai_epi32::<3>(gap));
    let new_hints = Lanes(to_array(_mm256_max_epi32(new, _mm256_set1_epi32(1))));
    let further = _mm256_cmpgt_epi32(frac, _mm256_set1_epi32(63));
    let nearest = _mm256_blendv_epi8(lower, upper, further);
    let gap = _mm256_and_si256(_mm256_sub_epi32(goal, nearest), coded);
    let new = _mm256_add_epi32(nearest, _mm256_srai_epi32::<5>(gap));
    let new_cells = Lanes(to_array(_mm256_max_epi32(new, _mm256_set1_epi32(1))));
    let cell = Lanes(to_array(_mm256_sub_epi32(cell, further)));
    for k in 0..8 {
        // SAFETY: the places of the gathers, or the next of these cells.
        unsafe {
            *hints.add(usize::from(run.hints[k] & 1023)) = new_hints.0[k];
            *cells.add(cell.0[k] as usize) = new_cells.0[k];
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn load<T>(from: &T) -> __m256i {
    const { assert!(size_of::<T>() == 32) };
    // SAFETY: 32 bytes for 32.
    unsafe { _mm256_loadu_si256((from as *const T).cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn store<T>(to: &mut T, v: __m256i) {
    const { assert!(size_of::<T>() == 32) };
    // SAFETY: 32 bytes for 32, of integers.
    unsafe { _mm256_storeu_si256((to as *mut T).cast(), v) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_half(from: &[u16; 8]) -> __m128i {
    // SAFETY: 16 bytes for 16.
    unsafe { _mm_loadu_si128(from.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn to_array(v: __m256i) -> [u32; 8] {
    // SAFETY: both are 32 bytes of integers.
    unsafe { std::mem::transmute(v) }
}

/// `stretch_tab[i]` for each lane `i < 4096`.
#[target_feature(enable = "avx2")]
#[inline]
fn stretch15x8(lt: &LogitTables, i: __m256i) -> __m256i {
    // SAFETY: `stretch_tab` comes first in `lt`, which goes on behind it: each lane reads the value
    // and the next two bytes.
    let v = unsafe { _mm256_i32gather_epi32::<2>((lt as *const LogitTables).cast(), i) };
    _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v))
}

/// `squash_tab[i]` for each lane `i` in `1..4096`.
#[target_feature(enable = "avx2")]
#[inline]
fn squash15x8(lt: &LogitTables, i: __m256i) -> __m256i {
    // SAFETY: `squash_tab` comes after the 4096 values of `stretch_tab`: each lane reads the value
    // and the two bytes before.
    let v = unsafe { _mm256_i32gather_epi32::<2>((lt as *const LogitTables).cast::<i16>().add(4095).cast(), i) };
    _mm256_srli_epi32::<16>(v)
}

/// Codes `l`, whose first byte `enc` has, as the scalar encoder does.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(super) fn encode_runs(m: &mut FastBwtCmModel, enc: &mut BinEnc, l: &[u8]) {
    let lt = logit_tables();
    let empty = Run {
        hints: [0; 8],
        len: 0,
        at: 0,
        symbol_at: 0,
        c1: 0,
        m1: 0,
        target: 0,
        prev_run_q: 0,
        run_q: 0,
        prev_rank_q: 0,
        rep_hist: 0,
        alike: 0,
    };
    let mut b = Batch { runs: [empty; RUNS], repeats: [0; RUNS], bits: [0; _] };
    let mut t = Tables::new();
    let mut s = State { i: 1, run_q: 0, rank_q: 0, rep_hist: 0, last_run: 0 };
    while s.i < l.len() {
        let f = parse(l, &mut s, &mut m.mtf, &mut b);
        model_runs(m, &mut t, lt, &b.runs[..f.runs], &mut b.bits);
        for &i in &b.repeats[..f.repeats] {
            let run = &b.runs[usize::from(i)];
            let mut at = usize::from(run.at) + 1;
            model_run_length(m, lt, run.c1, run.len, usize::from(run.prev_run_q), |bit, p| {
                b.bits[at] = (p << 1) as u16 | bit as u16;
                at += 1;
            });
        }
        enc.encode_all(&b.bits[..f.bits]);
    }
    if s.last_run > 0 {
        code_run(m, enc, lt, s.last_run, [s.run_q, s.rank_q], s.rep_hist);
    }
}

/// Index of a `[[[Prob15; 2]; 8]; 64]`, below its 1024 entries: `a0` and `a1` are the ranks whose
/// symbol goes on with a 0 and with a 1 at bit `k < 8`, and `rflag <= 1`.
#[inline(always)]
fn hint_index(a0: u32, a1: u32, k: usize, rflag: usize) -> usize {
    let first = |a: u32| mtf_qrank(a.trailing_zeros() as usize + 1);
    (first(a0) << 7) | (first(a1) << 4) | (k << 1) | rflag
}

/// Decodes the symbol after `c1 = m.mtf[0]`, which it is not, and trains the model like
/// [`model_symbol`]. Every bit waits for the one before, so the steps are scalar, without branches
/// on what was decoded.
///
/// # Safety
///
/// `prev_run_q` must be at most 3.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[inline]
pub(super) unsafe fn decode_symbol(
    m: &mut FastBwtCmModel,
    dec: &mut BinDec,
    lt: &LogitTables,
    prev_run_q: usize,
) -> u8 {
    let c1 = m.mtf[0];
    let c1_path = 256 | c1 as usize;
    let rflag = usize::from(prev_run_q > 0);
    let mut bmasks = [0u32; 8];
    mtf_bitplanes32_avx2(&m.mtf, &mut bmasks);
    let o1 = m.o1[c1 as usize].0.as_mut_ptr();
    let skip1 = m.skip1[m.mtf[1] as usize].0.as_mut_ptr();
    let hints = m.mtf_hint.as_mut_ptr() as *mut Prob15;
    let apm = m.nr_apm.t.as_mut_ptr() as *mut u16;
    let c1_count = m.et_fast.leaf(c1);
    let mut alive = u32::MAX;
    let mut node = 1usize;
    for (k, &bm) in bmasks.iter().enumerate() {
        // `c1` is no candidate: its count leaves the nodes it is under.
        let under = node == c1_path >> (8 - k);
        if k == 7 && under {
            return c1 ^ 1;
        }
        let drop = select_unpredictable(under, c1_count, 0);
        let drop1 = drop & (c1 as u32 >> (7 - k) & 1).wrapping_neg();
        let sm = (m.et_fast.inc >> (m.et_fast.smooth_shift as usize + k)) + 1;
        let (a0, a1) = (alive & !bm, alive & bm);
        let hint = hint_index(a0, a1, k, rflag);
        let sub = (k << 3) | (prev_run_q << 1) | (alive & 1) as usize;
        // SAFETY: `node < 256`: its child `2 * node + 1` is in the 512 entries of the tree. `hint` is
        // in the table, and `sub < 64` is one of the 64 mixers of four `i32` and of the 64 rows of 33
        // cells of the APM. `pos` is in `1..4096`, so the cells `pos >> 7` and the next are in a row.
        let bit = unsafe {
            let tree = m.et_fast.t.as_ptr();
            let all = *tree.add(node) - drop + 2 * sm;
            let ones = *tree.add(2 * node + 1) - drop1 + sm;
            let (p1, p2, p3) = (&mut *o1.add(node), &mut *skip1.add(node), &mut *hints.add(hint));
            let x0 = lt.stretch15(fast_prob15(ones, all, &RECIP_TABLE));
            let [x1, x2, x3] = [p1.get(), p2.get(), p3.get()].map(|p| lt.stretch15(p));
            let mx = &mut *(m.nr_mix.as_mut_ptr() as *mut Mix4).add(sub);
            // `Mix4::mix`, in 64 bits. In 32 bits LLVM makes it a vector product, which takes
            // longer to give the sum, and the next bit waits for it.
            let [w0, w1, w2, w3] = mx.w.map(i64::from);
            let sum = (w0 * x0 as i64 + w1 * x1 as i64) + (w2 * x2 as i64 + w3 * x3 as i64);
            let pos = ((sum as i32 >> 10).clamp(-2047, 2047) + 2048) as usize;
            let mix = *lt.squash_tab.get_unchecked(pos) as u32;
            let row = apm.add(33 * sub);
            let (cell, frac) = (row.add(pos >> 7), pos as u32 & 127);
            let refined = (*cell as u32 * (128 - frac) + *cell.add(1) as u32 * frac) >> 7;
            let bit = dec.decode_branchless((mix + refined * 3) >> 2);
            mx.upd::<true>(x0, x1, x2, x3, bit, mix, 19);
            let near = row.add((pos + 64) >> 7);
            *near = adapt15(*near, bit, 5);
            p1.upd(bit, 3);
            p2.upd(bit, 4);
            p3.upd(bit, 3);
            bit
        };
        alive = select_unpredictable(bit != 0, a1, a0);
        node = (node << 1) | bit as usize;
    }
    node as u8
}

#[cfg(test)]
mod tests;
